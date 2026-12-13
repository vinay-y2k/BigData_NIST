# NISTSphere Big Data Stock Intelligence Platform

A local-first, end-to-end financial analytics and forecasting platform modeled on the **NIST Big Data Reference Architecture (NBDRA)**. Designed to run smoothly on consumer hardware (16 GB RAM laptop) using Docker, PostgreSQL (`pgvector`), local Ollama LLMs, and Plotly Dash.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│               DATA PROVIDER & INGESTION (eda.py + Yahoo Finance)         │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ In-Memory StringIO + COPY (~5,366 rows/s)
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│            BIG DATA FRAMEWORK PROVIDER (PostgreSQL 16 + pgvector)        │
│   • 28 Equities (283K+ Ticks)      • 768-D HNSW Cosine Index (m=32)      |
│   • Least-Privilege Consumer Role  • Append-Only Query Audit Log         │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│           APPLICATION PROVIDER & SEMANTIC ROUTING GATEWAY                │
│   Input Firewall ──► Ollama (nomic-embed-text) ──► Cosine + Delta Gate   │
└──────────────────────────┬─────────────────────────┬─────────────────────┘
                           │                         │
          [Cache Hit: >= 0.76 & Delta >= 0.02]   [Cache Miss / Analytics]
                           │                         │
                           ▼                         ▼
         ┌─────────────────────────────────┐ ┌─────────────────────────────┐
         │      NL-DBA SQL FAST-PATH       │ │   AST-SANDBOXED QWEN AGENT  │
         │   (<5 ms Pre-Vetted SQL Bypass) │ │  (qwen2.5-coder:7b + Jail)  │
         └─────────────────┬───────────────┘ └──────────────┬──────────────┘
                           │                                │
                           └───────────────┬────────────────┘
                                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                 ANALYTICS & DATA CONSUMER TIER (Plotly Dash)             │
│  • Tab 1: 4-Model Forecasting Tournament (ARIMA, Prophet, LightGBM,      │
│           Chronos-Bolt) + 30-Day Walk-Forward Backtest Leaderboard       │
│  • Tab 2: Conversational Data Analyst + Headless Sweetviz EDA Reports    │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Automated Schema & Bulk Data Ingestion (`eda.py`):** Initializes PostgreSQL tables, builds the `pgvector` HNSW Cosine index (`m = 32, ef_construction = 128`), and streams **283,203 split-adjusted daily records across 28 equities** via an in-memory `io.StringIO` buffer and binary `COPY` protocol (~5,366 rows/sec), computing `price_velocity` (`close_price - open_price`) on the fly.
- **Sub-5ms Semantic Query Router (`semantic_router.py`):** Uses local `nomic-embed-text` (768-D) embeddings and Cosine similarity (`<=>`) with a **Relative Confidence Delta Gate** to fast-track recurring natural language queries directly to pre-vetted SQL templates.
- **Unified Historical & Forecast Code-Generation Analyst (`app.py`):** Uncached questions escalate to **`qwen2.5-coder:7b`** (via `litellm` + Ollama), executing sandboxed `pandas` queries with a unified `lookup_stock_price` helper (auto-routing past dates to historical closes and future dates to Tab 1's 4-model predictions) and a 3-tier output extraction cascade.
- **4-Pillar Forecasting Tournament (`forecasting_engine.py`):** Evaluates four distinct modeling paradigms on a **30-day walk-forward backtest (RMSE & MAPE)** before projecting a **12-month (365-day)** forecast over a 10-year zoomed historical baseline:
  1. **LightGBM:** Multivariate gradient-boosted trees utilizing `close_price`, `volume`, and `price_velocity` lags.
  2. **Chronos-Bolt (`amazon/chronos-bolt-tiny`):** Zero-shot pre-trained time-series foundation transformer.
  3. **ARIMA `(5, 1, 0)`:** Classical linear autoregressive shock baseline.
  4. **Prophet:** Additive structural curve fitting for multi-day and yearly seasonality.
- **Automated Exploratory Data Analysis (EDA):** Generates standalone, interactive **Sweetviz** statistical profiling reports on demand via a headless `Agg` Matplotlib backend.
- **NIST SP 1500-4 Security & Governance Controls:**
  - **Pre-Execution Input Firewall:** Regex filter blocking destructive DDL/DML commands (`DROP`, `TRUNCATE`, `DELETE`, `ALTER`) in `<1 ms`.
  - **AST Syntax Sandbox & Built-ins Jail:** Inspects generated Python AST nodes prior to `exec()`, blocking `import` statements, dunder escapes (`__builtins__`, `__class__`), and unsafe calls (`open`, `eval`, `exec`, `compile`).
  - **Database Least Privilege:** Separates admin ingestion credentials (`postgres`) from a restricted `nist_consumer` role (`SELECT`-only on market/vector tables, `INSERT`-only on audit logs) with a 3-second query timeout.
  - **Immutable Audit Provenance (`query_audit_log`):** Logs every prompt, routing path, Cosine confidence score, AST-verified code, and execution status (`SUCCESS`, `SECURITY_BLOCKED`, `ERROR`) to PostgreSQL.

---

## Project Structure

```text
project/
├── .env                        # Admin & least-privilege consumer DB credentials
├── .gitignore                  # Excludes secrets, virtual envs, SSL keys & HTML reports
├── pyproject.toml              # uv / Python project dependencies
├── uv.lock                     # Cross-platform dependency lockfile
├── requirements.txt            # Pinned pip requirements for standard venv users
└── src/
|    ├── eda.py                  # Schema initializer, HNSW index builder & bulk ingestion
|    ├── config_helper.py        # Centralized .env loader (admin vs. readonly consumer roles)
|    ├── semantic_router.py      # nomic-embed-text + pgvector HNSW gateway & cache seeder
|    ├── forecasting_engine.py   # 4-Model tournament & 30-day walk-forward backtester
|    ├── app.py                  # Unified HTTPS Plotly Dash application (Tabs 1 & 2)
|    └── assets/                 # Output directory for generated Sweetviz HTML reports
└──images/                       # Contains Live Demonstration image files
     ├── Dashboard_overview.png
     ├── Bottom-Half.png
     ├── Plotly-graph-Selective-zoom.png
     ├── MSFT-actual.png
     ├── Tab-2.png
     ├── Tab-2-1.png
     ├── Postgres-DB-Docker.png
     ├── Postgres-DB-tables.png
     └── Local-AI-model-used.png

```

---

## Prerequisites & Hardware Tuning

- **Python:** 3.12+ (managed via `uv` or standard `venv`)
- **Docker:** Running PostgreSQL 16 with `pgvector` extension
- **Ollama:** Installed locally with `nomic-embed-text` and `qwen2.5-coder:7b`

### 1. Start Resource-Constrained PostgreSQL Container

```bash
docker run -d \
  --name nist-stock-engine \
  -p 5432:5432 \
  -e POSTGRES_PASSWORD=YourAdminPassword \
  -e POSTGRES_DB=nist_bigdata \
  --memory="4g" \
  --cpus="2.0" \
  pgvector/pgvector:pg16
```

### 2. Pull Local Ollama Models & Set Laptop RAM Guardrails

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b

# Prevent Ollama from reserving excessive parallel KV-cache RAM on 16 GB laptops
\(env:OLLAMA_NUM_PARALLEL=1\)env:OLLAMA_MAX_LOADED_MODELS=1
```

---

## Installation & Running the Application

1. **Clone the repository and navigate to the project root:**

   ```bash
   git clone https://github.com/vinay-y2k/BigData_NIST.git
   cd BigData_NIST
   ```

2. **Create a Virtual Environment & Install Dependencies:**
   - **Option A: Using `uv` (Recommended — uses `uv.lock` for exact reproducibility):**

     ```powershell
     uv sync --frozen
     .venv\Scripts\activate
     ```

   - **Option B: Using Standard Python `venv` & `pip`:**
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     pip install --upgrade pip
     pip install -r requirements.txt
     ```
     _(On macOS/Linux, activate with `source .venv/bin/activate`)_.

3. **Configure Environment Variables (`.env` in project root):**

   ```env
   DB_NAME=nist_bigdata
   # Admin role (used by eda.py and semantic_router.py)
   DB_USER=postgres
   DB_PASSWORD=YourAdminPassword

   # Least-privilege consumer role (used by app.py and forecasting_engine.py)
   DB_CONSUMER_USER=nist_consumer
   DB_CONSUMER_PASSWORD=Consumer_ReadOnly_2026
   ```

4. **Initialize Schema & Ingest Historical Market Data:**

   ```powershell
   cd src
   python eda.py
   ```

   _(Creates `asset_metadata`, `price_velocity_ticks`, `market_analysis_cache`, the HNSW Cosine index, and streams historical ticks for 28 equities)._

5. **Create Least-Privilege Consumer Role & Audit Table in PostgreSQL:**

   ```sql
   CREATE TABLE IF NOT EXISTS query_audit_log (
       audit_id BIGSERIAL PRIMARY KEY,
       executed_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
       user_query TEXT NOT NULL,
       route_taken VARCHAR(30) NOT NULL,
       confidence_score DECIMAL(5,4),
       generated_code TEXT,
       status VARCHAR(20) NOT NULL
   );

   CREATE ROLE nist_consumer WITH LOGIN PASSWORD 'Consumer_ReadOnly_2026';
   GRANT CONNECT ON DATABASE nist_bigdata TO nist_consumer;
   GRANT USAGE ON SCHEMA public TO nist_consumer;
   GRANT SELECT ON asset_metadata, price_velocity_ticks, market_analysis_cache TO nist_consumer;
   GRANT INSERT, SELECT ON query_audit_log TO nist_consumer;
   GRANT USAGE, SELECT ON SEQUENCE query_audit_log_audit_id_seq TO nist_consumer;
   ```

6. **Seed the HNSW Semantic Router Cache:**

   ```powershell
   python semantic_router.py
   ```

7. **Launch the Unified Web Application:**
   ```powershell
   python app.py
   ```
   Open **`http://127.0.0:8050`** in your browser.

---

## Usage Guide

### Tab 1: 4-Model Forecasting Tournament

1. Select an equity ticker from the dropdown (e.g., `AAPL`, `MSFT`, `NVDA`).
2. Click **Run 4-Model Tournament** to view:
   - The **30-Day Walk-Forward Backtest Accuracy Leaderboard** ranked by lowest MAPE (%) and RMSE ($).
   - An interactive 10-year historical baseline chart connected to 12-month projections across all four models.

### Tab 2: AI Data Analyst & Sweetviz EDA

- **Fast-Path SQL Queries:** Ask standard metrics questions (e.g., _"Show maximum price velocity for all tickers"_, _"Show latest closing prices"_). Queries clearing the `0.76` Cosine similarity and `0.02` delta gates execute in `<5 ms`.
- **Historical & Future Price Lookups:** Ask "What was MSFT closing price on Nov 15, 2026?" (auto-resolves weekend/holiday dates to the nearest prior trading day) or "What is the predicted price of MSFT on March 15, 2027?" (pulls 4-model forecasts from Tab 1).
- **Ad-Hoc AI Analysis:** Ask custom questions (e.g., _"Which 5 tickers had the highest average daily trading volume in 2026?"_). Local `qwen2.5-coder:7b` synthesizes and runs live Pandas code against your dataset.
- **System Diagnostics:** Type `generate report` to compile an interactive Sweetviz statistical report saved to `src/assets/system_eda_report.html`.

---

## Live Demonstration Results

### Dashboard Overview (Tab-1)

![Dashboard Overview](images/Dashboard_overview.png)
![Dashboard Overview](images/Bottom-Half.png)

### MSFT stock price Prediction (Zoom of selected range)

![zoom of selected range](images/Plotly-graph-Selective-zoom.png)

### MSFT Actual price

![MSFT actual price](images/MSFT-actual.png)

### Tab-2 AI Data Analyst & Sweetviz EDA

![MSFT stock price prediction on a particular future date](images/Tab-2.png)

### Tab-2 General query answer

![Generic Query Answer](images/Tab-2-1.png)

### Local Postgres Database running inside Docker

![Docker VM](images/Postgres-DB-Docker.png)

### Postgres DB Tables , Audit Log ,NL-DBA SQL FAST PATH (query text examples)

![Local DB Tables](images/Postgres-DB-tables.png)

### Local AI model(Being used in Tab-2)

![QWEN-AI-Model-Loaded](images/Local-AI-model-used.png)

---

## AI Usage, Transparency & Risk Disclosure (NIST AI RMF Alignment)

In accordance with **NIST AI 100-1 (AI Risk Management Framework)** and software provenance best practices, this project discloses how Artificial Intelligence and Large Language Models are utilized across both **runtime operations** and **software development**:

### 1. Runtime AI Components Inside the Application

- **Semantic Query Routing (`nomic-embed-text`):** Converts natural language prompts into 768-dimensional embeddings locally via Ollama to match against pre-vetted SQL templates using Cosine similarity.
- **Natural-Language-to-Pandas Analyst (`qwen2.5-coder:7b`):** Generates Python `pandas` filtering code for ad-hoc analytical queries. All generated code is verified through a pre-execution **AST syntax tree sandbox**, restricted to a safe built-ins allowlist, executed in memory without write permissions, and exposed to the user via an expandable _"View AST-Verified Python Code"_ audit drawer.
- **Zero-Shot Foundation Forecasting (`amazon/chronos-bolt-tiny`):** Pre-trained transformer model used alongside statistical (`ARIMA`, `Prophet`) and gradient-boosted (`LightGBM`) models to generate comparative time-series projections.

### 2. Development & Documentation Assistance

- **AI-Assisted Engineering:** Used Google Gemini for boilerplate code and related debugging.

### 3. Financial & Analytical Disclaimer

- **Educational & Research Purpose Only:** All historical price analyses, backtest leaderboards (RMSE/MAPE), and 12-month model forecasts are provided strictly for **data engineering demonstration and academic/educational research**. Nothing generated by this platform constitutes financial, investment, or trading advice.

---

## Author

Vinay Reddy  
FA26-COMP-670 BIG DATA Final Project
