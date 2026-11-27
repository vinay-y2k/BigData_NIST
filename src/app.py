import os
import sys
from io import StringIO
import warnings
import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor
import matplotlib
matplotlib.use("Agg")

import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
import litellm
import sweetviz as sv

from config_helper import get_db_config
from semantic_router import SemanticRouter
from forecasting_engine import run_full_tournament

warnings.filterwarnings("ignore")

DB_CONFIG = get_db_config()
router = SemanticRouter(confidence_threshold=0.76, delta_gate=0.02)

# Ensure assets folder exists for Sweetviz HTML reports
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)


# --- RESILIENT LOCAL QWEN CODE-EXECUTION AGENT ---
class LocalQwenAnalyst:
    def __init__(self, model_name="ollama/qwen2.5-coder:7b", api_base="http://localhost:11434"):
        self.model_name = model_name
        self.api_base = api_base

    def ask(self, user_prompt: str, df: pd.DataFrame):
        schema_info = {col: str(dtype) for col, dtype in zip(df.columns, df.dtypes)}
        system_prompt = f"""
        You are an expert Python financial data analyst. You are given a pandas DataFrame named 'df' containing historical daily stock records across multiple tickers.
        Columns and types: {schema_info}

        Write ONLY valid, executable Python code to answer the user's request.
        Rules:
        1. Do NOT include markdown formatting, backticks, or explanations.
        2. Store the final answer (scalar, string, Series, or DataFrame) in a variable named 'result'.
        3. Do NOT redefine 'df' or read external files.
        4. 'df' contains multiple dates per ticker. When asked for "current", "latest", or "recent" prices/metrics, filter to the latest 'timestamp' per 'ticker' (e.g., df.sort_values('timestamp').groupby('ticker').last().reset_index()) and include 'ticker' and 'timestamp' in 'result'.
        5. Always include 'ticker' when returning per-stock metrics so results are identifiable.
        """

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

            print(f"\n💻 [QWEN GENERATED CODE]:\n{code}\n")

            local_env = {"df": df, "pd": pd, "result": None}
            old_stdout = sys.stdout
            captured = sys.stdout = StringIO()

            try:
                exec(code, {}, local_env)
            finally:
                sys.stdout = old_stdout

            printed_text = captured.getvalue().strip()

            # 3-Tier Output Extraction Cascade
            if local_env.get("result") is not None:
                return local_env["result"], code
            if printed_text:
                return printed_text, code

            # Fallback: evaluate the last non-empty line if written as an expression
            last_line = [ln.strip() for ln in code.splitlines() if ln.strip()][-1]
            return eval(last_line, {}, local_env), code

        except Exception as e:
            return f"❌ Code Execution Error: {str(e)}", ""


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
        finally:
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

    answer, generated_code = qwen_analyst.ask(clean_q, df)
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
    print("🚀 Launching NISTSphere Unified Platform at http://127.0.0")
    app.run(debug=True, dev_tools_hot_reload=False, port=8050)
