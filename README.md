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
│   • 28 Equities (283K+ Ticks)      • 768-D HNSW Cosine Index (m=32)      │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│           APPLICATION PROVIDER & SEMANTIC ROUTING GATEWAY                │
│     Ollama (nomic-embed-text) ──► Cosine Similarity + Delta Gate         │
└──────────────────────────┬─────────────────────────┬─────────────────────┘
                           │                         │
          [Cache Hit: >= 0.76 & Delta >= 0.02]   [Cache Miss / Analytics]
                           │                         │
                           ▼                         ▼
         ┌─────────────────────────────────┐ ┌─────────────────────────────┐
         │      NL-DBA SQL FAST-PATH       │ │   LOCAL QWEN CODER AGENT    │
         │   (<5 ms Pre-Vetted SQL Bypass) │ │  (qwen2.5-coder:7b Sandbox) │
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

- **Automated Schema & Bulk Data Ingestion (`eda.py`):** Initializes PostgreSQL tables, builds the `pgvector` HNSW Cosine index (`m = 32, ef_construction = 128`), and streams **283,203 daily records across 28 equities** via an in-memory `io.StringIO` buffer and binary `COPY` protocol (~5,366 rows/sec), computing `price_velocity` (`close_price - open_price`) on the fly.
- **Sub-5ms Semantic Query Router (`semantic_router.py`):** Uses local `nomic-embed-text` (768-D) embeddings and Cosine similarity (`<=>`) with a **Relative Confidence Delta Gate** to fast-track recurring natural language queries directly to SQL.
- **Local Code-Generation Fallback (`app.py`):** Uncached ad-hoc questions escalate to **`qwen2.5-coder:7b`** (via `litellm` + Ollama), generating and executing sandboxed `pandas` queries with a 3-tier output extraction cascade (`result` variable, captured `stdout`, or expression evaluation).
- **4-Pillar Forecasting Tournament (`forecasting_engine.py`):** Evaluates four distinct modeling paradigms on a **30-day walk-forward backtest (RMSE & MAPE)** before projecting a **12-month (365-day)** forecast over a 10-year zoomed historical baseline:
  1. **LightGBM:** Multivariate gradient-boosted trees utilizing `close_price`, `volume`, and `price_velocity` lags.
  2. **Chronos-Bolt (`amazon/chronos-bolt-tiny`):** Zero-shot pre-trained time-series foundation transformer.
  3. **ARIMA `(5, 1, 0)`:** Classical linear autoregressive shock baseline.
  4. **Prophet:** Additive structural curve fitting for multi-day and yearly seasonality.
- **Automated Exploratory Data Analysis (EDA):** Generates standalone, interactive **Sweetviz** statistical profiling reports on demand via a headless `Agg` Matplotlib backend.

---

## Project Structure

```text
project/
├── .env                        # Database credentials (DB_NAME, DB_USER, DB_PASSWORD)
├── pyproject.toml              # uv / Python project dependencies
└── src/
    ├── eda.py                  # Schema initializer, HNSW index builder & bulk data ingestion
    ├── config_helper.py        # Centralized .env loader & PostgreSQL connection config
    ├── semantic_router.py      # nomic-embed-text + pgvector HNSW gateway & cache seeder
    ├── forecasting_engine.py   # 4-Model tournament & 30-day walk-forward backtester
    ├── app.py                  # Unified Plotly Dash web application (Tabs 1 & 2)
    └── assets/                 # Output directory for generated Sweetviz HTML reports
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
  -e POSTGRES_PASSWORD=YourPassword \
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

1. **Install Python Dependencies:**

   ```powershell
   uv add dash plotly pandas numpy yfinance psycopg2-binary python-dotenv ollama litellm lightgbm scikit-learn statsmodels prophet chronos-forecasting torch sweetviz matplotlib
   ```

2. **Configure Environment Variables (`.env` in project root):**

   ```env
   DB_NAME=nist_bigdata
   DB_USER=postgres
   DB_PASSWORD=YourPassword
   ```

3. **Initialize Schema & Ingest Historical Market Data:**

   ```powershell
   cd src
   python eda.py
   ```

   _(Creates `asset_metadata`, `price_velocity_ticks`, `market_analysis_cache`, the HNSW Cosine index, and streams historical ticks for 28 equities)._

4. **Seed the HNSW Semantic Router Cache:**

   ```powershell
   python semantic_router.py
   ```

5. **Launch the Unified Web Application:**
   ```powershell
   python app.py
   ```
   Open **`http://127.0.0`** in your browser.

---

## Usage Guide

### Tab 1: 4-Model Forecasting Tournament

1. Select an equity ticker from the dropdown (e.g., `AAPL`, `MSFT`, `NVDA`).
2. Click **Run 4-Model Tournament** to view:
   - The **30-Day Walk-Forward Backtest Accuracy Leaderboard** ranked by lowest MAPE (%).
   - An interactive 10-year historical baseline chart connected to 12-month projections across all four models.

### Tab 2: AI Data Analyst & Sweetviz EDA

- **Fast-Path SQL Queries:** Ask standard metrics questions (e.g., _"Show maximum price velocity for all tickers"_, _"Show latest closing prices"_). Queries clearing the `0.76` Cosine similarity and `0.02` delta gates execute in `<5 ms`.
- **Ad-Hoc AI Analysis:** Ask custom questions (e.g., _"Which 5 tickers had the highest average daily trading volume in 2026?"_). Local `qwen2.5-coder:7b` synthesizes and runs live Pandas code against your dataset.
- **System Diagnostics:** Type `generate report` to compile an interactive Sweetviz statistical report saved to `src/assets/system_eda_report.html`.
