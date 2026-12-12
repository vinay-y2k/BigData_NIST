import os
import sys
from io import StringIO
import warnings
import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor
import matplotlib
matplotlib.use("Agg")
import ast
import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
import litellm
import sweetviz as sv
import re
from config_helper import get_db_config
from semantic_router import SemanticRouter
from forecasting_engine import run_full_tournament

warnings.filterwarnings("ignore")

DB_CONFIG = get_db_config(readonly=True)
router = SemanticRouter(confidence_threshold=0.76, delta_gate=0.02)

# Ensure assets folder exists for Sweetviz HTML reports
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

# Helper Functions
def get_stock_on_date(df: pd.DataFrame, ticker: str, date_str: str) -> pd.DataFrame:
    """Safely fetches a ticker's price on date_str, falling back to the nearest prior trading day."""
    target_ts = pd.to_datetime(date_str).normalize()
    sub = df[(df["ticker"] == ticker.upper()) & (df["timestamp"] <= target_ts)]
    if sub.empty:
        return pd.DataFrame({"message": [f"No data found for {ticker} on or before {date_str}"]})
    return sub.sort_values("timestamp").tail(1)[["ticker", "company_name", "timestamp", "close_price", "price_velocity"]]

# Shared in-memory store populated by Tab 1 (or on-demand by Tab 2)
FORECAST_CACHE = {}

def lookup_stock_price(df: pd.DataFrame, ticker: str, date_str: str) -> pd.DataFrame:
    """Returns actual historical close if date <= latest record, or 4-model forecast if date is in the future."""
    t = ticker.upper()
    target_ts = pd.to_datetime(date_str).normalize()
    max_hist_date = df["timestamp"].max().normalize()

    # 1. Historical lookup (falls back to nearest prior trading day for weekends/holidays)
    if target_ts <= max_hist_date:
        sub = df[(df["ticker"] == t) & (df["timestamp"] <= target_ts)]
        if sub.empty:
            return pd.DataFrame({"message": [f"No historical data found for {t} on or before {date_str}"]})
        return sub.sort_values("timestamp").tail(1)[["ticker", "company_name", "timestamp", "close_price", "price_velocity"]]

    # 2. Future 4-model forecast lookup
    if t not in FORECAST_CACHE:
        FORECAST_CACHE[t] = run_full_tournament(t, forecast_days=365, backtest_days=30)

    res = FORECAST_CACHE[t]
    f_df = pd.DataFrame({
        "date": pd.to_datetime(res["future_dates"]).normalize(),
        "ARIMA": res["forecasts"]["ARIMA"],
        "Prophet": res["forecasts"]["Prophet"],
        "LightGBM": res["forecasts"]["LightGBM"],
        "Chronos-Bolt": res["forecasts"]["Chronos-Bolt"],
    })

    match = f_df[f_df["date"] <= target_ts].tail(1)
    if match.empty:
        return pd.DataFrame({"message": [f"Date {date_str} is outside the 12-month forecast horizon."]})

    row = match.iloc[0]
    return pd.DataFrame([{
        "ticker": t,
        "forecast_date": row["date"].strftime("%Y-%m-%d"),
        "ARIMA ($)": round(float(row["ARIMA"]), 2),
        "Prophet ($)": round(float(row["Prophet"]), 2),
        "LightGBM ($)": round(float(row["LightGBM"]), 2),
        "Chronos-Bolt ($)": round(float(row["Chronos-Bolt"]), 2),
    }])


# Avoid Prompt-injected arbitrary Python code execution
class SecurityError(Exception):
    pass

SAFE_BUILTINS = {
    "__import__": __import__,
    "len": len, "min": min, "max": max, "sum": sum, "abs": abs,
    "round": round, "sorted": sorted, "list": list, "dict": dict,
    "set": set, "tuple": tuple, "str": str, "int": int, "float": float, "bool": bool,
}

ALLOWED_MODULES = {"datetime", "numpy", "pandas", "math"}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr"}

def validate_safe_ast(code_str: str):
    """Allows safe math/date/pandas imports while blocking OS/file/network imports and dunder escapes."""
    tree = ast.parse(code_str, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    raise SecurityError(f"Import of '{alias.name}' is blocked by NIST AST security policy.")
        if isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_MODULES:
                raise SecurityError(f"Import from '{node.module}' is blocked by NIST AST security policy.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SecurityError(f"Access to dunder attribute '{node.attr}' is blocked by policy.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SecurityError(f"Access to restricted identifier '{node.id}' is blocked by policy.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            raise SecurityError(f"Call to '{node.func.id}()' is blocked by NIST AST execution policy.")

# Audit logging
def log_audit_event(user_query: str, route_taken: str, confidence: float, status: str, generated_code: str = "", conn=None):
    """Inserts an append-only audit record, reusing an open connection if provided."""
    sql = """
        INSERT INTO query_audit_log (user_query, route_taken, confidence_score, generated_code, status)
        VALUES (%s, %s, %s, %s, %s);
    """
    owns_conn = conn is None
    try:
        if owns_conn:
            conn = psycopg2.connect(**DB_CONFIG)
        with conn.cursor() as cur:
            cur.execute(sql, (user_query, route_taken, round(float(confidence), 4), generated_code, status))
        conn.commit()
    except Exception as e:
        if conn:
            conn.rollback()
        print(f"⚠️ Audit DB logging warning: {e}")
    finally:
        if owns_conn and conn:
            conn.close()



# --- RESILIENT LOCAL QWEN CODE-EXECUTION AGENT ---
class LocalQwenAnalyst:
    def __init__(self, model_name="ollama/qwen2.5-coder:7b", api_base="http://localhost:11434"):
        self.model_name = model_name
        self.api_base = api_base

    def ask(self, user_prompt: str, df: pd.DataFrame):
        schema_info = {col: str(dtype) for col, dtype in zip(df.columns, df.dtypes)}
        max_date_str = df["timestamp"].max().strftime("%Y-%m-%d")
        system_prompt = f"""
        You are an expert Python financial data analyst. You are given a pandas DataFrame named 'df' containing historical daily stock records across multiple tickers.
        Columns and types: {schema_info}
        Available tickers in df: {sorted(df['ticker'].unique().tolist())}

        Write ONLY valid, executable Python code to answer the user's request.
        Rules:
        1. Do NOT include markdown formatting, backticks, or explanations.
        2. Store the final answer (scalar, string, Series, or DataFrame) in a variable named 'result'.
        3. Do NOT redefine 'df' or read external files.
        4. When asked for a stock's price (historical OR predicted) on a specific date, ALWAYS call: result = lookup_stock_price(df, 'TICKER', 'YYYY-MM-DD')
        5. When combining multiple conditions in pandas, ALWAYS wrap each condition in parentheses: (cond1) & (cond2).
        6. When a specific stock or ticker is mentioned, ALWAYS filter df['ticker'] == 'TICKER' (correcting obvious typos like APPL -> AAPL).
        7. Never use .iloc[0] blindly on a filtered DataFrame without checking if it is empty. When asked for a specific date that might be a weekend or market holiday, filter for dates <= target_date and take the last available trading row (e.g., sub[sub['timestamp'].dt.date <= target_date].sort_values('timestamp').tail(1)[['ticker', 'timestamp', 'close_price']]).
        8. When asked for "current", "latest", or "recent" prices/metrics, group by 'ticker' at the latest 'timestamp'.
        9. When asked for the "best performing" or "top performing" stock over a period, calculate percentage return per ticker: ((last_close - first_close) / first_close) * 100, and return a DataFrame with 'ticker', 'start_price', 'end_price', and 'return_pct' sorted descending.
        """
        code ="" # ensures except blocks always have a string to return
        try:
            response = litellm.completion(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                api_base=self.api_base,
                temperature=0.0,
            )
            code = response.choices[0].message.content.strip()

            # Strip markdown fences if the model included them anyway
            if "```python" in code:
                code = code.split("```python")[1].split("```")[0].strip()
            elif "```" in code:
                code = code.split("```")[1].split("```")[0].strip()

            # Auto-sanitize .dt.date so Pandas 3.x Timestamp comparisons never crash
            code = code.replace(".dt.date", "")

            print(f"\n💻 [QWEN GENERATED CODE]:\n{code}\n")
            
            # Verify code syntax tree before execution
            validate_safe_ast(code)
            local_env = {
                "__builtins__": SAFE_BUILTINS,
                "df": df,
                "pd": pd,
                "lookup_stock_price" :lookup_stock_price,
                "result": None,
            }

            # local_env = {"df": df, "pd": pd, "result": None}
            old_stdout = sys.stdout
            captured = sys.stdout = StringIO()

            try:
                # exec(code, {}, local_env)
                exec(code, {"__builtins__": SAFE_BUILTINS}, local_env)
            finally:
                sys.stdout = old_stdout

            printed_text = captured.getvalue().strip()

            # 3-Tier Output Extraction Cascade
            if local_env.get("result") is not None:
                return local_env["result"], code, "SUCCESS"
            if printed_text:
                return printed_text, code, "SUCCESS"

            # Fallback: evaluate the last non-empty line if written as an expression
            last_line = [ln.strip() for ln in code.splitlines() if ln.strip()][-1]
            # return eval(last_line, {}, local_env), code
            return eval(last_line, {"__builtins__": SAFE_BUILTINS}, local_env), code, "SUCCESS"

        except SecurityError as se:
            return f"Security Policy Blocked Execution: {str(se)}", code, "SECURITY_BLOCKED"
        except IndexError:
            return "No trading records matched that exact ticker or date (check ticker spelling or market holidays/weekends).", code, "EMPTY_RESULT"
        except Exception as e:
            return f"Code Execution Error: {str(e)}",code, "ERROR"


qwen_analyst = LocalQwenAnalyst()

# --- DASH APPLICATION LAYOUT ---
app = dash.Dash(__name__, assets_folder=ASSETS_DIR)

AVAILABLE_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "V", "XOM", "LLY", "COST", "AVGO", "AMD", "NFLX"
]

app.layout = html.Div(
    style={"fontFamily": "Segoe UI, Arial, sans-serif", "padding": "25px", "backgroundColor": "#f4f6f7", "minHeight": "100vh"},
    children=[
        html.H1("NISTSphere Big Data Stock Intelligence Platform", style={"textAlign": "center", "color": "#2c3e50", "marginBottom": "5px"}),
        html.P("PostgreSQL + pgvector HNSW Router • 4-Model Forecasting Tournament • Local Qwen & Sweetviz",
               style={"textAlign": "center", "color": "#7f8c8d", "marginBottom": "25px"}),

        dcc.Tabs(
            id="main-tabs",
            value="tab-forecast",
            persistence = True,
            persistence_type = "session",
            style={"maxWidth": "1200px", "margin": "0 auto"},
            children=[
                # ==================== TAB 1: 4-MODEL TOURNAMENT ====================
                dcc.Tab(
                    label="📈 4-Model Forecasting Tournament",
                    value="tab-forecast",
                    style={"padding": "12px", "fontWeight": "bold"},
                    selected_style={"padding": "12px", "fontWeight": "bold", "borderTop": "3px solid #2c3e50"},
                    children=[
                        html.Div(
                            style={"backgroundColor": "white", "padding": "25px", "borderRadius": "0 0 8px 8px", "boxShadow": "0 4px 12px rgba(0,0,0,0.05)"},
                            children=[
                                html.Div(
                                    style={"display": "flex", "alignItems": "center", "gap": "15px", "marginBottom": "20px"},
                                    children=[
                                        html.Label("Select Equity Ticker:", style={"fontWeight": "bold", "color": "#34495e"}),
                                        dcc.Dropdown(
                                            id="ticker-dropdown",
                                            options=[{"label": t, "value": t} for t in AVAILABLE_TICKERS],
                                            value="AAPL",
                                            clearable=False,
                                            style={"width": "220px"},
                                        ),
                                        html.Button(
                                            "Run 4-Model Tournament",
                                            id="run-forecast-btn",
                                            n_clicks=0,
                                            style={"padding": "10px 22px", "backgroundColor": "#2c3e50", "color": "white", "border": "none", "borderRadius": "4px", "fontWeight": "bold", "cursor": "pointer"},
                                        ),
                                    ],
                                ),
                                dcc.Loading(
                                    type="default",
                                    children=[
                                        html.Div(id="backtest-leaderboard-container", style={"marginBottom": "20px"}),
                                        dcc.Graph(id="tournament-graph", style={"height": "65vh"}),
                                    ],
                                ),
                            ],
                        )
                    ],
                ),

                # ==================== TAB 2: AI DATA ANALYST & EDA ====================
                dcc.Tab(
                    label="🧠 AI Data Analyst & Sweetviz EDA",
                    value="tab-analyst",
                    style={"padding": "12px", "fontWeight": "bold"},
                    selected_style={"padding": "12px", "fontWeight": "bold", "borderTop": "3px solid #27ae60"},
                    children=[
                        html.Div(
                            style={"backgroundColor": "white", "padding": "25px", "borderRadius": "0 0 8px 8px", "boxShadow": "0 4px 12px rgba(0,0,0,0.05)"},
                            children=[
                                html.Label(
                                    "Ask any question about your 283,203 stock records (or type 'generate report' for Sweetviz EDA):",
                                    style={"fontWeight": "bold", "color": "#34495e"},
                                ),
                                html.Div(
                                    style={"display": "flex", "gap": "12px", "marginTop": "10px", "marginBottom": "20px"},
                                    children=[
                                        dcc.Input(
                                            id="nl-query-input",
                                            type="text",
                                            placeholder="e.g., 'List all available tickers', 'Top 5 tickers by average close price', or 'generate report'",
                                                style={
                                                        "flex": "1",
                                                        "height": "46px",
                                                        "lineHeight": "46px",
                                                        "padding": "0 14px",
                                                        "fontSize": "15px",
                                                        "color": "#2c3e50",
                                                        "backgroundColor": "#ffffff",
                                                        "borderRadius": "4px",
                                                        "border": "1px solid #95a5a6",
                                                        "boxSizing": "border-box",
                                                    },
                                            # style={"flex": "1", "padding": "12px", "fontSize": "14px", "borderRadius": "4px", "border": "1px solid #bdc3c7"},
                                        ),
                                        
                                        html.Button(
                                                        "Execute Query",
                                                        id="run-nl-btn",
                                                        n_clicks=0,
                                                        style={
                                                            "height": "46px",
                                                            "padding": "0 28px",
                                                            "backgroundColor": "#27ae60",
                                                            "color": "white",
                                                            "border": "none",
                                                            "borderRadius": "4px",
                                                            "fontSize": "15px",
                                                            "fontWeight": "bold",
                                                            "cursor": "pointer",
                                                        },
                                                    ),

                                    ],
                                ),
                                html.Div(
                                    id="router-diagnostics-banner",
                                    style={"padding": "12px", "backgroundColor": "#ebf5fb", "borderLeft": "5px solid #3498db", "borderRadius": "4px", "fontFamily": "Courier New", "fontSize": "13px", "color": "#2c3e50", "marginBottom": "20px"},
                                    children="📟 Semantic Router & Local Qwen Analyst Ready.",
                                ),
                                dcc.Loading(type="default", children=html.Div(id="nl-output-viewport")),
                            ],
                        )
                    ],
                ),
            ],
        ),
    ],
)


# --- CALLBACK 1: 4-MODEL FORECASTING TOURNAMENT ---
@app.callback(
    [Output("backtest-leaderboard-container", "children"),
     Output("tournament-graph", "figure")],
    Input("run-forecast-btn", "n_clicks"),
    State("ticker-dropdown", "value"),
)
def update_forecast_tab(n_clicks, ticker):
    res = run_full_tournament(ticker, forecast_days=365, backtest_days=30)
    FORECAST_CACHE[ticker] = res
    # 1. Build 30-Day Walk-Forward Backtest Leaderboard
    leaderboard = html.Div([
        html.H4(f"🏆 30-Day Walk-Forward Backtest Accuracy Leaderboard ({ticker})", style={"color": "#2c3e50", "marginBottom": "8px"}),
        dash_table.DataTable(
            data=res["scorecard"],
            columns=[{"name": col, "id": col} for col in ["Model", "RMSE ($)", "MAPE (%)"]],
            style_header={"backgroundColor": "#2c3e50", "color": "white", "fontWeight": "bold"},
            style_cell={"padding": "8px 14px", "textAlign": "left", "fontFamily": "Segoe UI"},
            style_data_conditional=[{"if": {"row_index": 0}, "backgroundColor": "#eafaf1", "fontWeight": "bold"}],
        ),
    ])

    # 2. Build 10-Year Zoomed History + 12-Month Forecast Chart
    monthly_df = res["monthly_history"]
    future_dates = res["future_dates"]
    forecasts = res["forecasts"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_df["timestamp"].tolist(),
        y=monthly_df["close_price"].tolist(),
        mode="lines",
        name="Historical Close (Monthly Medians)",
        line=dict(color="#2c3e50", width=2.5),
    ))

    styles = {
        "ARIMA": dict(color="#e74c3c", width=2, dash="dot"),
        "Prophet": dict(color="#2ecc71", width=2, dash="dash"),
        "LightGBM": dict(color="#f39c12", width=2, dash="dashdot"),
        "Chronos-Bolt": dict(color="#8e44ad", width=2.5, dash="solid"),
    }

    for model_name, pred_values in forecasts.items():
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=pred_values,
            mode="lines",
            name=f"{model_name} (12-Mo)",
            line=styles[model_name],
        ))

    last_date = res["last_date"]
    fig.update_layout(
        title=dict(text=f"{ticker}: Last 10 Years Baseline vs. 12-Month 4-Model Tournament", x=0.5),
        xaxis_title="Timeline",
        yaxis_title="Split-Adjusted Price ($)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(range=[last_date - pd.DateOffset(years=10), last_date + pd.DateOffset(months=13)]),
    )

    return leaderboard, fig


# --- CALLBACK 2: SEMANTIC ROUTER + QWEN ANALYST + SWEETVIZ ---

DESTRUCTIVE_SQL_PATTERN = re.compile(
    r"\b(drop\s+(table|database|index|schema)|truncate\s+table|delete\s+from|alter\s+table|insert\s+into|update\s+\w+\s+set|grant\s+|revoke\s+)\b",
    re.IGNORECASE,
      )

@app.callback(
    [Output("router-diagnostics-banner", "children"),
     Output("nl-output-viewport", "children")],
    Input("run-nl-btn", "n_clicks"),
    State("nl-query-input", "value"),
)

def handle_nl_query(n_clicks, query_text):
    if not query_text or n_clicks == 0:
        return "📟 Semantic Router & Local Qwen Analyst Ready.", html.Div(
            "Enter a query above to test fast-track SQL routing, Qwen code generation, or Sweetviz EDA.",
            style={"color": "#95a5a6", "textAlign": "center", "padding": "30px"},
        )

    clean_q = query_text.strip()
    # Path 0: Pre-Execution Input Firewall (Blocks destructive SQL/DDL commands immediately)
    if DESTRUCTIVE_SQL_PATTERN.search(clean_q):
        log_audit_event(clean_q, "INPUT_FIREWALL", 0.0, "SECURITY_BLOCKED")
        return (
            " [ROUTE: INPUT FIREWALL BLOCKED] Destructive DDL/DML command rejected and audited.",
            html.Div(
                "Security Policy Violation: Destructive database commands (DROP, TRUNCATE, DELETE, ALTER) are strictly prohibited.",
                style={
                    "padding": "18px",
                    "backgroundColor": "#fdedec",
                    "border": "1px solid #e74c3c",
                    "color": "#c0392b",
                    "borderRadius": "4px",
                    "fontWeight": "bold",
                },
            ),
        )
    # Path 1: Sweetviz Exploratory Data Analysis Report
    if "report" in clean_q.lower() or "sweetviz" in clean_q.lower():
        conn = psycopg2.connect(**DB_CONFIG)
        try:
            df = pd.read_sql_query(
                """SELECT m.ticker, t.open_price, t.high_price, t.low_price, t.close_price, t.volume, t.price_velocity
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   WHERE t.timestamp >= '2025-01-01';""",
                conn,
            )
            for col in ["open_price", "high_price", "low_price", "close_price", "price_velocity"]:
                df[col] = df[col].astype(float)
        finally:
            log_audit_event(clean_q, "SWEETVIZ_EDA", 1.0, "SUCCESS")
            conn.close()

        report_path = os.path.join(ASSETS_DIR, "system_eda_report.html")
        report = sv.analyze(df, target_feat="price_velocity")
        report.show_html(filepath=report_path, open_browser=False)

        return (
            "📊 [ROUTE: SWEETVIZ EDA] Generated full statistical profile on modern market ticks.",
            html.Div([
                html.H4("✅ Sweetviz EDA Report Ready", style={"color": "#27ae60"}),
                html.A(
                    "Open Interactive Sweetviz Report in New Tab",
                    href="/assets/system_eda_report.html",
                    target="_blank",
                    style={"padding": "10px 20px", "backgroundColor": "#2c3e50", "color": "white", "textDecoration": "none", "borderRadius": "4px", "display": "inline-block", "marginTop": "10px"},
                ),
            ]),
        )

    # Path 2: Check pgvector HNSW Semantic Router First
    route_decision = router.route(clean_q)

    if route_decision["route"] == "SQL_BYPASS":
        conn = psycopg2.connect(**DB_CONFIG)
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET statement_timeout = 3000;")
                cur.execute(route_decision["sql"])
                rows = [dict(r) for r in cur.fetchall()]
            status = "SUCCESS"
        except Exception:
            conn.rollback()  # Clear failed transaction state so audit INSERT succeeds
            raise
        finally:
            log_audit_event(clean_q, "SQL_BYPASS", route_decision["confidence"], status, route_decision["sql"], conn=conn)
            conn.close()


        banner = (
            f"⚡ [ROUTE: SQL FAST-PATH HIT] Cosine Confidence: {route_decision['confidence']:.4f} | "
            f"Delta: {route_decision['delta']:.4f}"
        )
        table = dash_table.DataTable(
            data=rows,
            columns=[{"name": k, "id": k} for k in rows[0].keys()] if rows else [],
            style_header={"backgroundColor": "#2c3e50", "color": "white", "fontWeight": "bold"},
            style_cell={"padding": "10px", "textAlign": "left"},
        )
        return banner, table

    # Path 3: Escalate to Local Qwen Code-Generation Analyst
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        df = pd.read_sql_query(
            """SELECT m.ticker, m.company_name, t.timestamp, t.open_price, t.high_price, t.low_price,
                      t.close_price, t.volume, t.price_velocity
               FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
               WHERE t.timestamp >= '2025-01-01';""",
            conn,
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        for col in ["open_price", "high_price", "low_price", "close_price", "price_velocity"]:
            df[col] = df[col].astype(float)
    finally:
        conn.close()

    # Run Qwen + AST Sandbox purely in Python RAM 
    answer, generated_code, exec_status = qwen_analyst.ask(clean_q, df)
    # Call log_audit_event WITHOUT conn= (so conn=None -> opens Connection B for <5 ms, commits, and closes)
    log_audit_event(clean_q, "QWEN_ANALYST", route_decision["confidence"], exec_status, generated_code)
    banner = (
        f"🧠 [ROUTE: QWEN CODER FALLBACK] Cache Confidence ({route_decision['confidence']:.4f}) below 0.82 gate. "
        f"Synthesized live Pandas execution."
    )

    if isinstance(answer, pd.Series):
        answer = answer.reset_index()

    if isinstance(answer, pd.DataFrame):
        output_ui = dash_table.DataTable(
            data=answer.head(25).to_dict("records"),
            columns=[{"name": str(c), "id": str(c)} for c in answer.columns],
            style_header={"backgroundColor": "#27ae60", "color": "white", "fontWeight": "bold"},
            style_cell={"padding": "10px", "textAlign": "left"},
        )
    else:
        output_ui = html.Pre(
            str(answer),
            style={"padding": "18px", "backgroundColor": "#f8f9fa", "border": "1px solid #dce1e5", "borderRadius": "4px", "fontSize": "15px"},
        )

    return banner, html.Div([
        output_ui,
        html.Details([
            html.Summary("View Executed Python Code", style={"cursor": "pointer", "color": "#7f8c8d", "marginTop": "15px"}),
            html.Pre(generated_code, style={"backgroundColor": "#2c3e50", "color": "#2ecc71", "padding": "12px", "borderRadius": "4px", "fontSize": "12px"}),
        ]),
    ])


if __name__ == "__main__":
    print("Launching NISTSphere Unified Platform at http://127.0.0")
    app.run(debug=True, dev_tools_hot_reload=False, port=8050)
