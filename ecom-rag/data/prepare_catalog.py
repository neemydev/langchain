"""
Clean + enrich the Kaggle `mewbius/ecommerce-products` dump into an app-ready catalog.

The raw data carries only descriptive text + (for 247 rows) a category label.
It has NO price / stock / brand / rating. Those fields are SYNTHESIZED here
deterministically (seeded by product_id) so they are realistic, stable across
runs, and clearly flagged as synthetic via `data_source` on each field group.

Input : backend/data/kaggle/productsclassified.csv   (default seed, clean + labeled)
Output: backend/data/catalog.json   (list of product objects, ready for Postgres + Qdrant)
        backend/data/catalog.csv    (flat version for inspection / bulk load)

Usage : python3 backend/data/prepare_catalog.py [--source full] [--limit N]
Stdlib only — no third-party deps.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "kaggle"

# --- category normalization (fix source typos / unify) ---------------------
CATEGORY_FIXES = {
    "Wacthes": "Watches",
}

# --- synthetic price bands (USD) per category: (min, max) ------------------
# Reasonable retail bands for an outdoor/sporting-goods store. Default fallback used
# for any category not listed.
PRICE_BANDS = {
    "Jackets": (60, 300), "Shirts": (20, 90), "Shoes": (70, 200), "Boots": (90, 280),
    "Bags": (30, 200), "Pants": (40, 150), "Fishing Tools": (15, 400), "Socks": (8, 35),
    "Headwear": (12, 60), "Underwear": (10, 40), "Slippers": (25, 70), "Baselayers": (30, 100),
    "Shorts": (25, 80), "Sunglasses": (40, 250), "Tables": (50, 400), "Vests": (40, 180),
    "Dog Accessories": (10, 80), "Portable Lights": (15, 120), "Chairs": (30, 250),
    "Swimwear": (25, 90), "Snowshoes": (100, 350), "Protective Clothing": (30, 200),
    "Footwear Accessories": (8, 50), "Stoves": (40, 300), "Locks": (15, 90),
    "Lamps": (20, 150), "Sheets": (25, 120), "Cabinets": (80, 600), "Rugs": (40, 300),
    "Knives": (20, 200), "Bedding Covers": (30, 150), "Sleeping Bags": (60, 400),
    "Blankets": (25, 120), "Pillows": (15, 80), "Suspenders": (15, 50), "Towels": (10, 50),
    "Bicycles": (250, 2000), "Couches": (300, 1500), "Patches": (5, 25), "Games": (15, 80),
    "Watches": (40, 500), "Scarves": (15, 60), "Gloves": (15, 90), "Kayak Accessories": (20, 200),
    "Knife Accessories": (10, 80), "Car Accessories": (15, 150), "Paddleboards": (300, 1200),
    "Dresses": (40, 180), "Binoculars": (50, 600), "Kayaks": (300, 1500),
    "Bicycle Accessories": (15, 200), "Shower Shelters": (40, 200), "Belts": (20, 80),
}
DEFAULT_BAND = (20, 150)

# --- known brands seen in this catalog (extend as needed) ------------------
KNOWN_BRANDS = [
    "Vasque", "Merrell", "Pearl Izumi", "Streamlight", "Columbia", "The North Face",
    "Patagonia", "Carhartt", "Under Armour", "Nike", "Adidas", "Danner", "Keen",
    "Salomon", "Smith", "Oakley", "YETI", "Coleman", "Cabela's", "Bass Pro",
    "Browning", "Remington", "Mossy Oak", "RealTree", "Wrangler", "Levi's",
    "Timberland", "Sorel", "Wolverine", "Garmin", "Leatherman", "Buck", "Gerber",
    "Petzl", "Black Diamond", "Osprey", "Marmot", "Mountain Hardwear", "Filson",
    "Orvis", "Simms", "Shimano", "Rapala", "Plano", "Igloo", "Stanley", "Thermos",
]
GENDER_PREFIX = re.compile(r"^(Men's|Women's|Kids'|Kid's|Youth|Boys'|Girls'|Toddler)\s+", re.I)

HTML_NOISE = re.compile(r"[{}<>]|container-message|font-size|\.icon|line-height|color:\s*#|Chat with an Expert|Questions\?")


def stable_rng(product_id: str):
    """Deterministic float in [0,1) derived from the product id."""
    h = hashlib.sha256(product_id.encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def parse_list(raw: str) -> list[str]:
    """Parse a stringified python list like "['Red', 'Blue']" -> ['Red','Blue']."""
    raw = (raw or "").strip()
    if not raw or raw == "[]":
        return []
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        return [str(val).strip()]
    except (ValueError, SyntaxError):
        return [raw] if raw else []


def clean_description(description: str, fulldescription: str) -> str:
    """Prefer the clean `description`; fall back to clean bullets from `fulldescription`."""
    items = parse_list(description)
    text = " ".join(items).strip()
    if text and not HTML_NOISE.search(text):
        return text
    # fall back: keep only clean, human-readable bullets from fulldescription
    bullets = parse_list(fulldescription)
    clean = [
        b for b in bullets
        if b and not HTML_NOISE.search(b) and len(b) < 240
        and b not in ("Specs", "Construction", "Features")
    ]
    return " ".join(clean[:6]).strip() or (text or "No description available.")


def extract_brand(name: str) -> str:
    for b in KNOWN_BRANDS:
        if re.search(rf"\b{re.escape(b)}\b", name, re.I):
            return b
    # heuristic: word following a gender prefix is often the brand
    stripped = GENDER_PREFIX.sub("", name).strip()
    first = stripped.split()[0] if stripped else ""
    if first[:1].isupper() and first.isalpha() and len(first) > 2:
        return first
    return "Generic"


def derive_gender(name: str) -> str:
    n = name.lower()
    if "women" in n or "girls" in n:
        return "women"
    if "men" in n or "boys" in n:  # after women check (women contains 'men')
        return "men"
    if "kid" in n or "youth" in n or "toddler" in n:
        return "kids"
    return "unisex"


SOFT_TAG_KEYWORDS = [
    "waterproof", "insulated", "lightweight", "breathable", "fleece", "wool",
    "leather", "down", "hooded", "rugged", "windproof", "quick-dry", "merino",
]


def derive_tags(text: str) -> list[str]:
    low = text.lower()
    return [t for t in SOFT_TAG_KEYWORDS if t in low]


def build_product(row: dict, category: str | None) -> dict:
    name = (row.get("name") or "").strip()
    url = (row.get("url") or "").strip()
    # itemid is itself a stringified list (often "[]"); take first element if present
    itemid_list = parse_list(row.get("itemid", ""))
    itemid = itemid_list[0] if itemid_list else ""

    # stable id: real itemid if present, else hash of name+url
    product_id = itemid or "gen-" + hashlib.sha1(f"{name}|{url}".encode()).hexdigest()[:12]

    category = CATEGORY_FIXES.get(category, category) if category else None
    colors = parse_list(row.get("colorname", ""))
    description = clean_description(row.get("description", ""), row.get("fulldescription", ""))
    brand = extract_brand(name)
    gender = derive_gender(name)
    tags = derive_tags(f"{name} {description}")

    # --- synthetic commerce fields (deterministic) ---
    r = stable_rng(product_id)
    lo, hi = PRICE_BANDS.get(category or "", DEFAULT_BAND)
    price = round(lo + r * (hi - lo), 2)
    r2 = stable_rng(product_id + "stock")
    in_stock = r2 > 0.15  # ~15% out of stock
    stock_quantity = 0 if not in_stock else int(1 + stable_rng(product_id + "qty") * 200)
    rating = round(3.5 + stable_rng(product_id + "rate") * 1.5, 1)

    # links: the source `url` is a stale 2020 L.L.Bean page (dead → keep only as reference).
    # serve an internal product_url + a placeholder image until real assets exist.
    image_url = f"https://placehold.co/600x400?text={quote(category or 'Product')}"

    return {
        "product_id": product_id,
        "sku": "SKU-" + hashlib.sha1(product_id.encode()).hexdigest()[:10].upper(),
        "name": name,
        "brand": brand,
        "category": category,
        "gender": gender,
        "colors": colors,
        "description": description,
        "tags": tags,
        "product_url": f"/products/{product_id}",
        "image_url": image_url,
        "source_url": url,  # stale reference only — do NOT show to customers
        # --- synthetic / placeholder fields (no real source data) ---
        "price": price,
        "currency": "USD",
        "in_stock": in_stock,
        "stock_quantity": stock_quantity,
        "rating": rating,
        "_synthetic_fields": ["price", "in_stock", "stock_quantity", "rating", "image_url"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["classified", "full"], default="classified",
                    help="classified = 247 clean labeled rows (default); full = ~50k unlabeled")
    ap.add_argument("--limit", type=int, default=0, help="cap number of rows (0 = all)")
    args = ap.parse_args()

    if args.source == "classified":
        src = RAW_DIR / "productsclassified.csv"
        has_category = True
    else:
        src = RAW_DIR / "productsfull.csv"
        has_category = False

    seen_ids: set[str] = set()
    products: list[dict] = []
    skipped = 0

    with src.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if args.limit and len(products) >= args.limit:
                break
            if not (row.get("name") or "").strip():
                skipped += 1
                continue
            category = row.get("Classification") if has_category else None
            p = build_product(row, category)
            if p["product_id"] in seen_ids:  # dedup
                skipped += 1
                continue
            seen_ids.add(p["product_id"])
            products.append(p)

    # --- write JSON (app source of truth) ---
    out_json = DATA_DIR / "catalog.json"
    out_json.write_text(json.dumps(products, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- write flat CSV (inspection / bulk load) ---
    out_csv = DATA_DIR / "catalog.csv"
    fields = ["product_id", "sku", "name", "brand", "category", "gender", "colors",
              "description", "tags", "product_url", "image_url", "source_url",
              "price", "currency", "in_stock", "stock_quantity", "rating"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for p in products:
            row = dict(p)
            row["colors"] = "|".join(p["colors"])
            row["tags"] = "|".join(p["tags"])
            w.writerow(row)

    # --- stats ---
    from collections import Counter
    cats = Counter(p["category"] for p in products)
    brands = Counter(p["brand"] for p in products)
    in_stock = sum(1 for p in products if p["in_stock"])
    prices = [p["price"] for p in products]
    print(f"source            : {src.name}")
    print(f"products written  : {len(products)}  (skipped {skipped})")
    print(f"categories        : {len(cats)}")
    print(f"in stock          : {in_stock}/{len(products)}")
    print(f"price range (synthetic): ${min(prices):.2f} - ${max(prices):.2f}")
    print(f"top brands        : {', '.join(f'{b}({n})' for b, n in brands.most_common(6))}")
    print(f"-> {out_json}")
    print(f"-> {out_csv}")


if __name__ == "__main__":
    main()
