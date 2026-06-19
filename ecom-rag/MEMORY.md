# E-commerce Sales Agent — Design Memory

Portable record of the decisions and insights from the design sessions. Clone the repo
on any machine and this travels with it. Full diagrams live in
[docs/ecommerce-sales-agent-architecture.pdf](docs/ecommerce-sales-agent-architecture.pdf)
(source: the matching `.html`, regenerate with the command at the bottom).

---

## 1. What we're building

A **conversational, multi-capability e-commerce sales agent** (web chat widget). Four jobs:

| Capability | Visible to user? | Mechanism | Store |
|---|---|---|---|
| Answer policy/FAQ + product questions | Yes (the chat) | Retrieval tools | ParadeDB |
| Capture leads with priority | **No — silent** | Async post-turn extractor | Postgres |
| Log complaints as tickets | **Yes — must confirm** | `create_ticket` tool | Postgres |
| Stay on-topic, sales-first | Yes (persona) | System-prompt guardrail | — |

Session starts with a brief in-chat form: **name + email mandatory, phone optional**
(phone asked later, e.g. when logging a ticket).

---

## 2. Architecture — Approach A (chosen)

**Single `create_agent` (LangChain 1.x, runs on LangGraph) + a silent background lead-extractor.**
Tools: `search_policies`, `search_products`, `catalog_lookup`, `create_ticket`, `lookup_ticket`.

- **Why not multi-agent/supervisor:** only ~3 real capabilities, and "answer questions" + "sell"
  are one persona. A router LLM call adds latency/cost for no gain. `create_agent` is LangGraph
  underneath, so the complaint flow can be promoted to a structured subgraph later **without a rewrite**.
- **Memory:** LangGraph **Postgres checkpointer** = agent working state, keyed by conversation/thread id.
  Your own `messages` table = canonical, admin-readable transcript (humans append manual replies there).
- **Human handoff:** "no special handling" today. Added an `ai_enabled` flag on `conversations` so the
  admin panel can mute the bot per-thread later, ~free.

### The defining rule (most important subtlety)
- **Lead capture = silent SIDE-CHANNEL, not a tool.** A post-turn structured-extraction pass runs
  async, off the reply path → the customer is never told their info was recorded. If it were a tool,
  the model could blurt "I've saved your info."
- **Complaints = explicit tool** with a **mandatory confirmation** ("ticket #123 logged, team will
  respond"). Same Postgres, opposite visibility.

---

## 3. RAG choice — Agentic RAG (not a chain, not Self-RAG/CRAG)

- **Agentic RAG (RAG-as-a-tool)** because retrieval is one capability among several. A fixed
  `retrieve → generate` 2-step chain can't host the other tools or routing.
- **Skip Self-RAG / CRAG (grade→rewrite→regenerate loop) in v1** — adds 2–3 LLM calls/turn; premature
  for a sales bot. The agent's tool-loop already gives "retry with a better query" for free.
- Doc note: the old standalone *Self-RAG* / *CRAG* tutorials are gone — folded into LangChain's
  **"Agentic RAG with self-correction"** tutorial (`oss/python/langgraph/agentic-rag`).
- Optional later: a lightweight **groundedness check** only on policy answers (returns/warranty),
  where a wrong answer is costly.

---

## 4. Retrieval Quality Layer (fixes the `top_k` problem)

Problem: fixed `top_k=10` sent ~5000 tokens to answer a 250-token refund question — mostly noise.
Embedding cosine gives *neighbors*, not a yes/no on relevance.

**Every retrieval tool routes through:** `metadata filter → over-fetch (k=20) → rerank → score-threshold → return ≤N`.

Fixes, by impact:
1. **Score threshold + small cap** (drop fixed k) — `search_type="similarity_score_threshold"`,
   `search_kwargs={"score_threshold": 0.5, "k": 6}`. Biggest, cheapest win.
2. **Over-fetch → rerank → keep top 3** — `ContextualCompressionRetriever` + cross-encoder
   (Cohere rerank / FlashRank local). Precision ~30% → ~80%+.
3. **Metadata routing** — tag chunks `{doc_type, topic}`; filter before vector search.
4. **Right-size chunks** — chunk policies by section/heading, not fixed 1000-char windows. One chunk
   should fully answer. (Over-chunking is the usual root cause of "needed 10 chunks".)
5. **Separate collections** — `policies` vs `products`.
6. (Optional) **LLM relevance grader** = the CRAG step. Only if 1–5 insufficient.

**v1: do 1 + 3 + 4 + 5 now (near-free); add 2 (reranker) for products. Defer 6.**

**Measure, don't guess:**
- *Offline:* 30–50 rows of `{question → correct_doc_id}`; compute hit-rate@k, MRR/nDCG,
  RAGAS context precision/recall. Sweep k & threshold against it.
- *Online:* LangSmith **retriever traces** (query→doc_ids→scores→tokens). Track **retrieval precision**
  (relevant/retrieved) and **context efficiency** (answer tokens / context tokens).

---

## 5. Product retrieval — 3 tiers (key insight: products ≠ policies)

A product catalog is **structured data**, but a *conversational* store invites fuzzy intent
("presents for children", "a cup with images on it") that no `WHERE` clause captures. So:

| Query | Engine | Why |
|---|---|---|
| Exact ID / SKU ("product 297896") | **Postgres PK lookup — NOT search** | O(1), exact; never route an ID through a ranker |
| Discovery ("Moab 2 boots under $150", "gifts for kids") | **ParadeDB hybrid: dense (pgvector) + BM25 (pg_search), app-side RRF + SQL filter** | dense=meaning, BM25=exact tokens/model names |
| Truth / aggregate ("cheapest", counts, live price) | **Postgres SQL** | sorting/aggregation + authoritative price/stock |

- **DECISION (changed from Qdrant):** one store — **ParadeDB** (Postgres + `pg_search` BM25 + `pgvector` dense).
  Dropped Qdrant. Reasons: kills the Postgres↔Qdrant sync class of bugs; filters are SQL on real
  columns (typed, transactional with source of truth); robust + fast at our scale (10²–10⁵ products);
  also sidesteps the `fastembed`/`onnxruntime` wheel that won't build on Intel mac.
- **How hybrid works:** `pg_search` BM25 (`CREATE INDEX USING bm25`, query `@@@`, `paradedb.score()`)
  and `pgvector` HNSW (`<=>`). Fetch top-N from each, fuse with **RRF (k=60)** in app code
  (`retrieval/product_search.py`). No server-side fusion — by design, one SQL table per side.
- **Tools:** `search_products(query, filters)` → tiers 1&2 hybrid (graceful BM25-only if no embeddings/key)
  · `catalog_lookup(...)` → exact/aggregate.
- **No sync rule needed:** embedding, BM25 index, filter columns, and the row all live in one table.
- Verified live: "Merrell Moab" (BM25 exact) and "keep me warm camping in winter" (pure dense) both work.
- Cohere `embed-english-v3.0` (1024-dim) for dense; reranker (`rerank-english-v3.0`) is the next
  Retrieval-Quality-Layer step to trim loose RRF tails.

---

## 6. Data stores

**ParadeDB = the single store** for everything (also feeds the admin panel):

| Table | Notes |
|---|---|
| `products` | from `catalog.json` (upsert by product_id); has `search_text` (BM25 index) + `embedding vector(1024)` (HNSW) in the same row — no external mirror |
| `conversations` | session_id, customer_email/name, phone, status, `ai_enabled`, created_at |
| `messages` | role, content, tool_calls — admin-panel source of truth; humans append here |
| `leads` | upserted **silently** by the extractor; signals(jsonb), priority, score |
| `tickets` | created by `create_ticket`; category, priority, status — confirmed to user |
| `checkpoints` | LangGraph Postgres checkpointer (agent working memory) |

Indexes on `products`: `products_bm25` (USING bm25 over product_id+name+brand+category+search_text),
`products_embedding_hnsw` (pgvector cosine), plus B-tree on category/brand/price/in_stock for filters.
Policies KB will be a second BM25+vector table (same pattern).

Lead priority = **hybrid**: LLM extracts signals (intent, budget, product interest, timeline,
repeat questions, contact completeness) → **code applies the scoring formula** → High/Med/Low.

---

## 7. Catalog data (Kaggle `mewbius/ecommerce-products`)

Source = an **L.L.Bean scrape (~2020)**. Labeled subset → **242 clean products, 53 categories**.
A ~50k unlabeled set exists (`productsfull*.csv`) for scale once categorized.

**Raw-data landmines (all handled in `data/prepare_catalog.py`):**
- **No price / stock / brand / images** in the source.
- Fields are **stringified Python lists** (`['Red']`, `[]`); `fulldescription` is full of HTML/CSS;
  `itemid` ~30% missing; product `url`s are **dead** (redirect to a generic page).

**Pipeline output** (`data/catalog.json` + `.csv`):
- Parse lists, strip HTML, generate stable IDs (hash of name+url when itemid missing), dedup.
- Enrich: `brand` (known-brand list + heuristic), `category` (typo-fixed), `gender`, `tags`
  (waterproof/insulated/…), cleaned `description`.
- **Synthetic, deterministic (seeded by product_id), flagged in `_synthetic_fields`:**
  `price` (per-category bands), `in_stock`, `stock_quantity`, `rating`, `image_url` (placehold.co).
- Dead `url` kept reference-only as `source_url`; serve internal `product_url = /products/{id}`.
- **Before production:** swap in real images, real price/stock, verified brand.

---

## 8. Stack & setup

- **Stack:** FastAPI (SSE streaming) · LangChain 1.x `create_agent` · LangGraph 1.x (Postgres checkpointer)
  · ParadeDB (Postgres + `pg_search` BM25 + `pgvector` dense, app-side RRF) · Cohere (embed + rerank) · Anthropic/OpenAI
  · reranker (Cohere/FlashRank) · LangSmith (tracing+eval) · RAGAS (offline eval).
- **MCP / tools added this project:**
  - LangChain docs MCP: `claude mcp add --transport http docs-langchain https://docs.langchain.com/mcp`
  - Kaggle: used the **official `kaggle` CLI** (`uv tool install kaggle`) instead of a community MCP
    (the PyPI `kaggle-mcp` has CVE-2026-7149; the other uses `curl|sh`). Public datasets download
    without auth via `https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>`.

---

## 9. Build phases

0. **Catalog data ✓ done** — `prepare_catalog.py` → `catalog.json` (242 products).
1. **Foundations** — Postgres schema + migrations; load `catalog.json` → `products`; chunk & index
   products into ParadeDB (BM25 + pgvector indexes); policies KB next (same pattern).
2. **Retrieval tools** — `search_policies`, `search_products` (3-tier), `catalog_lookup` + Retrieval Quality Layer.
3. **Agent core** — `create_agent` + system prompt (persona, scope guardrail) + checkpointer; FastAPI SSE `/chat`.
4. **Complaints** — `create_ticket` / `lookup_ticket` + confirmation behavior.
5. **Silent leads** — async post-turn extractor: structured extraction → hybrid scoring → upsert.
6. **Eval & observe** — LangSmith tracing; offline retrieval eval set; precision/efficiency dashboards.

---

## 10. Handy commands

```bash
# Bring up ParadeDB (single store)
cd ecom-rag && docker compose up -d

# Re-run catalog prep (classified seed; --source full for the ~50k set)
python3 data/prepare_catalog.py

# Load catalog.json -> Postgres products (no API key needed)
PYTHONPATH=src uv run python -m ecom_rag.ingestion.load_products

# Embed with Cohere + build HNSW index (needs COHERE_API_KEY in .env)
PYTHONPATH=src uv run python -m ecom_rag.ingestion.index_embeddings

# Hybrid search smoke test (BM25 + dense, RRF)
PYTHONPATH=src uv run python -m ecom_rag.retrieval.product_search "warm winter jacket" --max-price 150 --in-stock

# Regenerate the architecture PDF from the HTML
cd docs && "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="ecommerce-sales-agent-architecture.pdf" \
  "file://$PWD/ecommerce-sales-agent-architecture.html"
```

> **Embedding granularity:** one vector **per product** (242 vectors, no chunking) — products are
> short structured records, not long documents. **Ingestion is custom logic** (not LangChain's
> CSVLoader): `prepare_catalog.py` cleans CSV→`catalog.json`, `load_products.py` upserts via
> SQLAlchemy, `index_embeddings.py` builds one doc-string per row and calls `CohereEmbeddings`
> directly into the `pgvector` column. LangChain is used for the embeddings model, the (later)
> reranker, and the agent — not for loading/splitting.
