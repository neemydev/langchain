# E-commerce Sales Agent — Implementation Guide

> **Purpose.** This is the authoritative engineering spec for a conversational e-commerce
> sales agent built with **LangChain 1.x `create_agent`** over a **single ParadeDB store**
> (Postgres + `pg_search` BM25 + `pgvector` dense). It documents the complete flow, the RAG
> strategy, and every tool — both what is already **built** and what is **to build**.
>
> **Audience.** An engineer (or Claude) implementing this in a production codebase. Every
> component is specified with exact schemas, function contracts, and behavior. Where a
> component is not yet built, the spec is complete enough to implement directly.

**Legend:** `[BUILT]` = implemented & verified · `[TO BUILD]` = designed, not yet implemented.

---

## 0. Table of contents

1. System overview
2. The single-store data layer (ParadeDB)
3. RAG strategy (the core — read this carefully)
4. The agent (create_agent)
5. Tools
   - 5.1 `search_products` — product RAG `[BUILT]`
   - 5.2 `lookup_product` — exact fetch `[BUILT]`
   - 5.3 `search_policies` — FAQ/policy RAG `[TO BUILD]`
   - 5.4 `create_ticket` — complaints `[TO BUILD]`
   - 5.5 `lookup_ticket` — ticket status `[TO BUILD]`
   - 5.6 Silent lead capture — side-channel, NOT a tool `[TO BUILD]`
6. End-to-end request flow
7. Web/API layer
8. Conventions, env, and gotchas
9. Build roadmap

---

## 1. System overview

A single conversational agent that:

| Capability | Visible to user? | Mechanism | Status |
|---|---|---|---|
| Answer product questions / recommend | Yes | `search_products` (RAG) + `lookup_product` | `[BUILT]` |
| Answer policy/FAQ questions | Yes | `search_policies` (RAG) | `[TO BUILD]` |
| Log complaints as tickets | **Yes — must confirm** | `create_ticket` / `lookup_ticket` | `[TO BUILD]` |
| Capture leads with priority | **No — silent** | post-turn extractor (side-channel) | `[TO BUILD]` |
| Stay on-topic, sales-first | Yes | system prompt | `[BUILT]` |

**Architecture decisions (do not re-litigate):**

- **Approach A — one `create_agent`, fixed tool set.** Not multi-agent. The complaint flow can
  become a LangGraph subgraph later without a rewrite, because `create_agent` runs on LangGraph.
- **Single store: ParadeDB.** One Postgres instance holds the source-of-truth rows, the BM25
  lexical index (`pg_search`), and the dense vectors (`pgvector`). **No external vector DB, no
  sync layer.** This was a deliberate choice over Qdrant: it removes the Postgres↔vector-store
  sync class of bugs and keeps filters as typed SQL on real columns.
- **Lead capture is a side-channel, never a tool.** A tool would let the model announce "I saved
  your info." Capture runs *after* the turn, off the reply path.
- **Complaints are an explicit tool with a mandatory confirmation** ("your ticket is logged").

### Component / file map (current)

```
ecom-rag/
  docker-compose.yml                 ParadeDB (PG18 + pg_search + pgvector)
  .env / .env.example                config
  data/
    prepare_catalog.py               raw CSV → clean catalog.json (custom logic)
    catalog.json                     242 enriched products
  src/ecom_rag/
    config.py                        pydantic-settings (DB url, Cohere, models)
    db/
      models.py                      SQLAlchemy: Product (+ EMBEDDING_DIM=1024)
      session.py                     engine + init_db() (extensions, indexes)
    ingestion/
      load_products.py               catalog.json → products (upsert)         [BUILT]
      index_embeddings.py            Cohere embed → embedding col → HNSW       [BUILT]
    retrieval/
      product_search.py              hybrid search + RRF + rerank + lookup     [BUILT]
    agent/
      tools.py                       @tool search_products, lookup_product     [BUILT]
      agent.py                       create_agent + model + system prompt      [BUILT]
      chat.py                        terminal REPL                             [BUILT]
    web/
      server.py                      FastAPI POST /api/chat + serve UI         [BUILT]
  web/index.html                     single-file chat UI                        [BUILT]
  app.py                             uvicorn entrypoint
```

---

## 2. The single-store data layer (ParadeDB)

**One container** (`docker-compose.yml`), image `paradedb/paradedb:latest` (Postgres 18). Two
extensions, enabled once at init:

```sql
CREATE EXTENSION IF NOT EXISTS pg_search;  -- BM25 (Okapi) via tantivy
CREATE EXTENSION IF NOT EXISTS vector;     -- pgvector dense ANN
```

> **PG18 gotcha:** mount the volume at `/var/lib/postgresql` (NOT `/var/lib/postgresql/data`).

### 2.1 `products` `[BUILT]` — source of truth + lexical + dense, all in one row

Actual live schema (242 rows). One product = one row = one embedding (no chunking — see §3.4).

```sql
CREATE TABLE products (
  product_id      text PRIMARY KEY,        -- real itemid, or generated hash when missing
  sku             text UNIQUE,
  name            text NOT NULL,
  brand           text,
  category        text,
  gender          text,
  colors          text[]  NOT NULL DEFAULT '{}',
  description     text,
  tags            text[]  NOT NULL DEFAULT '{}',
  product_url     text,                     -- internal: /products/{id}
  image_url       text,                     -- placeholder (placehold.co) until real assets
  source_url      text,                     -- stale ref; NEVER shown to users
  price           numeric(10,2),            -- SYNTHETIC in seed data
  currency        text NOT NULL DEFAULT 'USD',
  in_stock        boolean NOT NULL DEFAULT true,   -- SYNTHETIC
  stock_quantity  integer NOT NULL DEFAULT 0,      -- SYNTHETIC
  rating          numeric(2,1),                    -- SYNTHETIC
  search_text     text,                     -- denormalized BM25 field (see below)
  embedding       vector(1024),             -- Cohere embed-english-v3.0; NULL until indexed
  updated_at      timestamptz NOT NULL DEFAULT now()
);
```

**Indexes (8):**

```sql
-- lexical (pg_search)
CREATE INDEX products_bm25 ON products
  USING bm25 (product_id, name, brand, category, search_text)
  WITH (key_field='product_id');
-- dense (pgvector)
CREATE INDEX products_embedding_hnsw ON products
  USING hnsw (embedding vector_cosine_ops);
-- structured filters (core Postgres B-tree)
CREATE INDEX products_category_idx ON products (category);
CREATE INDEX products_brand_idx    ON products (brand);
CREATE INDEX products_price_idx    ON products (price);
CREATE INDEX products_in_stock_idx ON products (in_stock);
-- + products_pkey, products_sku_key (auto)
```

**`search_text`** is built at load time = `name + brand + category + description + colors + tags`
joined with spaces. It is the BM25 document. `embedding` is the Cohere vector of a slightly
different doc string (see §3.4).

**Query primitives:**
- BM25: `WHERE search_text @@@ 'warm waterproof boots' ORDER BY paradedb.score(product_id) DESC`
- Dense: `ORDER BY embedding <=> CAST(:qvec AS vector)` (cosine distance, lower = closer)
- Filters: plain SQL `WHERE price <= 150 AND in_stock AND category ILIKE 'Boots'`

### 2.2 `policies` `[TO BUILD]` — FAQ/policy KB (chunked)

Unlike products, policy docs are **long and chunked** (see §3.5). Same hybrid pattern.

```sql
CREATE TABLE policies (
  chunk_id     text PRIMARY KEY,            -- e.g. "returns#sec-3"
  doc          text NOT NULL,               -- "returns", "shipping", "warranty"
  topic        text,                        -- finer tag, e.g. "refund-window"
  title        text,                        -- section heading
  content      text NOT NULL,               -- the chunk text (one focused section)
  search_text  text NOT NULL,               -- = title + content (BM25 field)
  embedding    vector(1024),
  source       text,                        -- file/page for citation
  updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX policies_bm25 ON policies
  USING bm25 (chunk_id, title, doc, topic, search_text) WITH (key_field='chunk_id');
CREATE INDEX policies_embedding_hnsw ON policies USING hnsw (embedding vector_cosine_ops);
CREATE INDEX policies_doc_idx ON policies (doc);
```

### 2.3 `conversations` / `messages` `[TO BUILD]` — transcript + admin panel

```sql
CREATE TABLE conversations (
  session_id     text PRIMARY KEY,          -- = the agent thread_id
  customer_name  text,
  customer_email text,
  customer_phone text,
  status         text NOT NULL DEFAULT 'active',
  ai_enabled     boolean NOT NULL DEFAULT true,   -- admin can mute the bot per thread
  created_at     timestamptz NOT NULL DEFAULT now(),
  updated_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE messages (
  id              bigserial PRIMARY KEY,
  conversation_id text NOT NULL REFERENCES conversations(session_id),
  role            text NOT NULL,            -- 'user' | 'assistant' | 'tool' | 'human-agent'
  content         text,
  tool_calls      jsonb,
  created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_conv_idx ON messages (conversation_id, created_at);
```

`messages` is the **source of truth the admin panel reads**, and where a human agent appends
manual replies (`role='human-agent'`). The LangGraph checkpointer (see §4.3) is the agent's
working memory; the canonical transcript is this table.

### 2.4 `leads` `[TO BUILD]` and `tickets` `[TO BUILD]`

```sql
CREATE TABLE leads (
  id              bigserial PRIMARY KEY,
  conversation_id text NOT NULL REFERENCES conversations(session_id),
  name            text,
  email           text,
  phone           text,
  product_interest text,
  signals         jsonb,                    -- extracted signals (see §5.6)
  score           integer,                  -- 0..100
  priority        text,                     -- 'high' | 'medium' | 'low'
  status          text NOT NULL DEFAULT 'new',
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (conversation_id)                  -- upsert per conversation
);

CREATE TABLE tickets (
  id              bigserial PRIMARY KEY,
  ticket_ref      text UNIQUE NOT NULL,     -- human-facing, e.g. "TKT-000042"
  conversation_id text NOT NULL REFERENCES conversations(session_id),
  customer_name   text,
  customer_email  text,
  customer_phone  text,
  category        text,                     -- 'damaged' | 'delivery' | 'billing' | 'other'
  description     text NOT NULL,
  priority        text NOT NULL DEFAULT 'normal',
  status          text NOT NULL DEFAULT 'open',
  created_at      timestamptz NOT NULL DEFAULT now()
);
```

---

## 3. RAG strategy (the core)

### 3.1 What kind of RAG

**Agentic RAG (RAG-as-a-tool).** Retrieval is one capability among several; the LLM decides
*when* and *how* to retrieve. There is **no fixed `retrieve→generate` chain** — that couldn't host
the other tools. There is **no Self-RAG / CRAG grade-rewrite-regenerate loop** in v1 (premature
cost). The agent's natural tool loop already gives "search again with a better query."

### 3.2 Hybrid retrieval = BM25 ⊕ dense, fused by RRF, then reranked

Dense embeddings capture **meaning** ("keep me warm camping" → parkas, snowshoes) but **blur exact
tokens** (brand/model/SKU). BM25 captures **exact tokens** ("Merrell Moab", "SKU-9F40") but misses
intent. We run **both** and fuse. Then a **cross-encoder reranker** sharpens the final order.

This is the **Retrieval Quality Layer**, applied identically to products and (when built) policies:

```
            ┌──────────── structured filters (SQL on real columns) ───────────┐
query ──►   │  BM25 top-30  ┐                                                  │
            │               ├─► RRF fuse (k=60) ─► top-25 ─► Cohere rerank ─►  top-N
            │  dense top-30 ┘                                                  │
            └──────────────────────────────────────────────────────────────── ┘
```

Parameters (in `retrieval/product_search.py`): `CANDIDATES=30` per arm, `RRF_K=60`,
`RERANK_POOL=25`, default `limit=6–8`.

**Why this fixes the classic `top_k=10` waste:** a fixed top-k dumps 10 loosely-related chunks
into context. Here, filters cut the candidate pool, RRF promotes agreement between lexical and
semantic, and the reranker drops the tail — so the agent sees only the few genuinely relevant items.

### 3.3 RRF (Reciprocal Rank Fusion) — exact algorithm

```python
RRF_K = 60
def rrf(*ranked_id_lists):
    scores = {}
    for ids in ranked_id_lists:
        for rank, pid in enumerate(ids):          # rank = 0-based position
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)   # best-first
```

Rank-based (not score-based) fusion → no need to normalize BM25 scores against cosine distances.

### 3.4 Embedding strategy — one vector per product, NO chunking

A product is a short record (~30–60 tokens). **Do not chunk products.** Chunking would scatter one
item across vectors and hurt retrieval. 242 products → 242 vectors.

- **Model:** Cohere `embed-english-v3.0` → **1024 dims** (must match `vector(1024)`).
- **Input types (critical):** documents use `input_type=search_document`; queries use
  `input_type=search_query`. LangChain's `CohereEmbeddings.embed_documents()` vs `embed_query()`
  handle this automatically — always use the matching method.
- **Doc string embedded** (`index_embeddings.embed_doc_text`): `"{name}. {description}. ({category} | {colors} | {tags})"`.
- **Batch limit:** 96 texts per Cohere call (242 → 3 batches).
- **Build the HNSW index AFTER populating embeddings** (don't index NULLs).

**Limitations to respect:** max input ≈ 512 tokens (truncates beyond) → the reason policies are
chunked; fixed output dim → switching models means re-embedding everything; rate limits (trial key
= 20 calls/min).

### 3.5 Policy/FAQ chunking strategy `[TO BUILD]`

Policies ARE long documents → chunk them:

1. **Load** the source (PDF/MD/HTML) → text.
2. **Split by section/heading** (not fixed 1000-char windows) so each chunk is **one focused
   topic** under the embedding token limit. Use `RecursiveCharacterTextSplitter` with headings as
   primary separators, target ~200–400 tokens, ~40-token overlap. Tag each chunk with `doc` and
   `topic`.
3. **Embed** each chunk (same Cohere model/dims) → `policies.embedding`; set `search_text =
   title + content`.
4. **Retrieve** with the same Retrieval Quality Layer (§3.2). Optionally filter by `doc`/`topic`.
5. **Cite:** return `source`/`title` with each chunk so the agent can attribute its answer.

> Optional hardening (defer): a lightweight **groundedness check** on policy answers (LLM verifies
> the answer is supported by the retrieved chunks) for returns/warranty, where a wrong answer is
> costly. This is the only place a CRAG-style step is worth it.

### 3.6 Three retrieval tiers (route by query shape)

| Query shape | Engine | Tool |
|---|---|---|
| Exact id / SKU ("product 297896") | Postgres PK lookup — **not search** | `lookup_product` |
| Discovery ("warm boots under $150") | Hybrid (BM25⊕dense, RRF, rerank) + SQL filter | `search_products` |
| Truth / aggregate ("cheapest", counts) | Plain SQL (sort/aggregate) | extend `lookup_product` or a `catalog_query` tool |

---

## 4. The agent (`create_agent`)

### 4.1 Construction `[BUILT]`

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver   # → swap for PostgresSaver (§4.3)

agent = create_agent(
    model=get_chat_model(),       # ChatCohere("command-a-03-2025") | Claude via env
    tools=TOOLS,                  # [search_products, lookup_product, ...add the rest]
    system_prompt=SYSTEM_PROMPT,
    checkpointer=MemorySaver(),
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": user_text}]},
    config={"configurable": {"thread_id": session_id}, "recursion_limit": 12},
)
reply = result["messages"][-1].content
```

### 4.2 Model

Configured as `"provider:model"` in settings (`chat_model`). Default
`cohere:command-a-03-2025` (Cohere supports tool calling). **To use Claude:** set
`chat_model="anthropic:claude-sonnet-4-6"` and `ANTHROPIC_API_KEY` — no code change. (In a real
product, prefer Claude for the agent reasoning; Cohere remains the embed + rerank provider.)

### 4.3 Memory / persistence

- **Now `[BUILT]`:** `MemorySaver` (in-process; resets on restart), keyed by `thread_id = session_id`.
- **Production `[TO BUILD]`:** `PostgresSaver` (from `langgraph-checkpoint-postgres`, already
  installed) against the **same ParadeDB**. Convert the SQLAlchemy URL
  (`postgresql+psycopg://…`) to a plain DSN (`postgresql://…`), call `checkpointer.setup()` once,
  and pass it to `create_agent`. Independently, persist each turn to the `messages` table for the
  admin panel.

### 4.4 System prompt (current `[BUILT]`, extend for new tools)

Current prompt enforces: sales-first persona; use `search_products` for discovery and
`lookup_product` for exact ids; **only recommend tool-returned products (never invent)**; always
mention price + stock; politely redirect off-topic. **When adding the new tools, extend it** with:
- **Policies:** "For questions about shipping, returns, warranty, or store policy, use
  `search_policies` and answer ONLY from the retrieved text; cite the policy section."
- **Complaints:** "If the user reports a problem (damaged item, late/wrong delivery, billing),
  express empathy, collect the missing details (what happened, order/product, and a phone number if
  not known), call `create_ticket`, then CONFIRM with the ticket reference and that the team will
  follow up."
- **Leads:** say **nothing** — lead capture is invisible (handled outside the agent; see §5.6).

---

## 5. Tools

> Tool authoring: LangChain 1.x `@tool` decorator. The **docstring is the tool's contract the LLM
> reads** — keep it precise. Tools return a **string** (LLM-facing summary), not raw objects.

### 5.1 `search_products` — product RAG `[BUILT]`

**Purpose:** product discovery by need/style/brand/model. Runs the full Retrieval Quality Layer.

**Signature:**
```python
@tool
def search_products(query: str, category: str | None = None, brand: str | None = None,
                    min_price: float | None = None, max_price: float | None = None,
                    in_stock_only: bool = False, limit: int = 6) -> str: ...
```

**Behavior:** builds `ProductFilters` → `retrieval.product_search.search_products()`:
BM25(30) ⊕ dense(30) → RRF → top-25 → Cohere rerank → top-`limit`. Filters apply inside **both**
arms as SQL. Returns a formatted list: `[id] name | brand · category | $price · in/out of stock · rating★`.

**Degrades gracefully:** no Cohere key → BM25-only; no embeddings → BM25-only; rerank skipped if no
key. Returns `"No matching products found."` when empty.

### 5.2 `lookup_product` — exact fetch `[BUILT]`

```python
@tool
def lookup_product(product_id: str | None = None, sku: str | None = None) -> str: ...
```
Exact `WHERE product_id = … | sku = …`. Use ONLY when the user gives an exact identifier. Never
routes an id through the ranker.

### 5.3 `search_policies` — FAQ/policy RAG `[TO BUILD]`

**Purpose:** answer shipping/returns/warranty/policy questions from the `policies` KB.

**Signature:**
```python
@tool
def search_policies(query: str, doc: str | None = None, limit: int = 4) -> str:
    """Search store policies & FAQs (shipping, returns, warranty, sizing).
    Use for any question about how the store works — NOT for product discovery.
    Args:
        query: the user's policy question in natural language.
        doc: optional filter — one of 'returns','shipping','warranty','faq'.
        limit: max policy snippets to return (default 4).
    """
```

**Implementation:** identical Retrieval Quality Layer as products, over the `policies` table
(BM25 on `search_text`, dense on `embedding`, RRF, Cohere rerank). Apply `WHERE doc = :doc` when
provided. **Return the chunk text + its `title`/`source`** so the agent can cite. The agent must
answer **only** from returned chunks and say "I don't have that in our policies" if nothing matches.

### 5.4 `create_ticket` — complaints `[TO BUILD]`

**Purpose:** log a customer complaint. **User-facing and must be confirmed.**

**Signature:**
```python
@tool
def create_ticket(category: str, description: str, conversation_id: str,
                  customer_email: str | None = None,
                  customer_phone: str | None = None) -> str:
    """Log a customer complaint as a support ticket. Call this only after you have
    gathered: (1) what went wrong, (2) the affected order/product if any, and
    (3) a contact phone or email. Returns the ticket reference to share with the user.
    Args:
        category: 'damaged' | 'delivery' | 'billing' | 'other'.
        description: clear summary of the problem in the customer's words.
        conversation_id: the current session id.
        customer_email / customer_phone: contact for follow-up.
    """
```

**Implementation:** insert into `tickets`, generate `ticket_ref` (e.g. `TKT-%06d` from the id),
default `status='open'`. Return e.g. `"Ticket TKT-000042 created."`.

**Agent behavior (system prompt):** detect complaint → empathize → gather missing fields (ask for
phone if unknown) → `create_ticket` → **explicitly confirm**: "I've logged ticket **TKT-000042** —
our team will reach out about your damaged boots shortly." This confirmation is **mandatory** (the
opposite of silent lead capture).

### 5.5 `lookup_ticket` — ticket status `[TO BUILD]`

```python
@tool
def lookup_ticket(ticket_ref: str | None = None, customer_email: str | None = None) -> str:
    """Look up the status of an existing support ticket by reference or customer email."""
```
Reads `tickets`; returns ref, category, status, created_at. Used when a returning user asks "what's
the status of my complaint?"

### 5.6 Silent lead capture — side-channel, NOT a tool `[TO BUILD]`

**This is the single most important behavioral rule. Lead capture is NOT a tool** — if it were, the
model could announce it. It runs **after** each agent turn, **off the reply path**, and is invisible
to the user.

**Where it runs:** in the API layer (`web/server.py`), after producing the reply, fire a background
task (e.g. FastAPI `BackgroundTasks` or an async task) so it never blocks or appears in the response.

**Two steps — LLM extraction, then code scoring (hybrid):**

**Step 1 — structured extraction (LLM).** Run a separate structured-output call over the
conversation (NOT the agent; a plain `model.with_structured_output(LeadSignals)` call):

```python
from pydantic import BaseModel, Field

class LeadSignals(BaseModel):
    has_buying_intent: bool = Field(description="Did the user express intent to buy?")
    budget_mentioned: float | None = Field(description="Stated budget in USD, if any")
    product_interest: str | None = Field(description="Category/product they're interested in")
    timeline: str | None = Field(description="When they plan to buy, if mentioned")
    asked_for_human: bool
    contact_complete: bool = Field(description="Do we have name + email (+ phone)?")
```

**Step 2 — deterministic scoring (code).** Convert signals → a 0–100 score → bucket. Code owns the
formula so it's auditable:

```python
def score_lead(s: LeadSignals) -> tuple[int, str]:
    score = 0
    if s.has_buying_intent:      score += 40
    if s.product_interest:       score += 20
    if s.budget_mentioned:       score += 15
    if s.timeline:               score += 15
    if s.contact_complete:       score += 10
    priority = "high" if score >= 70 else "medium" if score >= 40 else "low"
    return score, priority
```

**Step 3 — upsert** into `leads` (UNIQUE on `conversation_id`): name/email/phone from the
conversation form, `signals` = the JSON, `score`, `priority`. **Never reflected in the reply.**

---

## 6. End-to-end request flow (single turn)

```
USER text ──► POST /api/chat {session_id, message}
                 │
                 ▼
   agent.invoke({messages:[user]}, thread_id=session_id)
                 │
   ┌─────────────┴───────────── agent loop (LangGraph) ───────────────┐
   │ LLM turn 1: pick tool + extract args                             │  Cohere chat #1
   │   → search_products(query, filters) | lookup_product |           │
   │     search_policies | create_ticket | lookup_ticket              │
   │ TOOL executes:                                                   │
   │   search_*: filter → BM25⊕dense → RRF → rerank → top-N           │  Cohere embed #1 + rerank #1
   │   create_ticket: INSERT → ticket_ref                             │
   │ LLM turn 2: compose final reply from ToolMessage                 │  Cohere chat #2
   └──────────────────────────────┬──────────────────────────────────┘
                                   ▼
            reply  ──►  {reply}  ──►  UI renders
                                   │
                 (background, off reply path)  ──►  Step1 extract → Step2 score → Step3 upsert lead
                                   │
                 persist user+assistant turns → messages table (admin panel)
```

One discovery turn ≈ **4 Cohere calls** (chat→tool, embed, rerank, chat→answer) + 1 background
extraction call. Respect the trial limit (20/min).

---

## 7. Web / API layer `[BUILT]`

**Endpoint contract:**

```
POST /api/chat
  body:  { "session_id": string, "message": string }
  200:   { "reply": string }
  errors are caught server-side and returned as a friendly reply (never 500 to the UI)

GET /            → serves web/index.html (single-file chat UI)
GET /healthz     → { "status": "ok" }
```

- The agent is **built once at startup** and reused; `MemorySaver` persists across requests within
  the process. Each browser session sends a `session_id` (UUID) used as `thread_id`.
- Endpoint is a **sync `def`** → FastAPI runs it in a threadpool (agent.invoke is blocking).
- UI is one `web/index.html`: message list, typing indicator, suggestion chips, renders replies with
  `textContent` (no XSS). **Use a secure-context-safe UUID** (fallback when `crypto.randomUUID` is
  absent on plain-HTTP origins).

**Production additions `[TO BUILD]`:** persist turns to `messages`; fire the lead extractor as a
background task; check `conversations.ai_enabled` before replying (so the admin panel can mute the
bot per thread); SSE token streaming for nicer UX.

---

## 8. Conventions, env, and gotchas

**Env (`.env`):**
```
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/ecommerce_agent
COHERE_API_KEY=...            # embed + rerank + (default) chat
EMBEDDING_MODEL=embed-english-v3.0   # 1024 dims — must match vector(1024)
RERANK_MODEL=rerank-english-v3.0
# CHAT_MODEL via settings: cohere:command-a-03-2025  (or anthropic:claude-sonnet-4-6 + ANTHROPIC_API_KEY)
```

**Gotchas (each cost us real time — honor them):**
- **Cohere model names drift** — `command-r-plus` was retired; current flagship is
  `command-a-03-2025`. Verify model availability when wiring.
- **Cohere trial = 20 calls/min.** Each turn ≈ 4 calls. Catch rate-limit errors and degrade.
- **ParadeDB PG18** wants the volume at `/var/lib/postgresql` (not `/data`).
- **`crypto.randomUUID()`** only exists in secure contexts (HTTPS/localhost) — always fall back.
- **Embedding input_type** must differ for docs vs queries — use `embed_documents` / `embed_query`.
- **Build HNSW after** embeddings exist, not before.
- **Synthetic fields** in seed data (`price/stock/rating/image_url`) are flagged in
  `_synthetic_fields`; replace with real data before production.

**Run:**
```bash
cd ecom-rag && docker compose up -d
PYTHONPATH=src uv run python -m ecom_rag.ingestion.load_products      # structured + BM25
PYTHONPATH=src uv run python -m ecom_rag.ingestion.index_embeddings   # dense + HNSW (needs key)
PYTHONPATH=src uv run uvicorn ecom_rag.web.server:app --port 8000     # API + UI
```

---

## 9. Build roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Catalog data: clean + enrich → `catalog.json` (242) | `[BUILT]` |
| 1 | ParadeDB store; `products` schema + BM25/HNSW; load + embed | `[BUILT]` |
| 2 | Hybrid retrieval + RRF + rerank; `search_products`, `lookup_product` | `[BUILT]` |
| 3 | `create_agent` + sales persona + scope guardrail | `[BUILT]` |
| 4 | FastAPI `/api/chat` + chat UI | `[BUILT]` |
| 5 | **Policy/FAQ KB**: `policies` table + chunking ingest + `search_policies` | `[TO BUILD]` |
| 6 | **Complaints**: `create_ticket` / `lookup_ticket` + confirmation behavior | `[TO BUILD]` |
| 7 | **Silent lead capture**: post-turn extractor → score → upsert | `[TO BUILD]` |
| 8 | **Persistence**: PostgresSaver checkpointer + `messages`/`conversations` tables | `[TO BUILD]` |
| 9 | Admin panel hooks (`ai_enabled`, human-agent replies), SSE streaming | `[TO BUILD]` |

**Implementation order recommendation:** 8 (persistence — everything else builds on it) → 5
(policies) → 6 (complaints) → 7 (leads) → 9 (admin/streaming).

---

*End of guide. Every `[TO BUILD]` item above is specified to the level needed to implement directly:
table DDL, tool signatures + docstrings, behavior, and the exact RAG pipeline. Keep the two
inviolable rules: **lead capture is silent (side-channel, never a tool)** and **complaints are always
confirmed**.*
