import psycopg2
from psycopg2.extras import RealDictCursor
import ollama
from config_helper import get_db_config

DB_CONFIG = get_db_config(readonly=False)

class SemanticRouter:
    def __init__(self, confidence_threshold=0.82, delta_gate=0.04):
        self.confidence_threshold = confidence_threshold
        self.delta_gate = delta_gate
        self.embed_model = "nomic-embed-text"

    def _embed(self, text: str) -> str:
        vec = ollama.embeddings(model=self.embed_model, prompt=text)["embedding"]
        return "[" + ",".join(map(str, vec)) + "]"

    def seed_default_routes(self):
        """Seeds core fast-path SQL templates into the HNSW cache."""
        templates = [
            (
                "Show maximum price velocity for all tickers",
                """SELECT m.ticker, m.company_name, ROUND(MAX(t.price_velocity), 2) AS max_velocity
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   GROUP BY m.ticker, m.company_name ORDER BY max_velocity DESC LIMIT 10;"""
            ),
            (
                "List all available tickers in the database",
                """SELECT asset_id, ticker, company_name FROM asset_metadata ORDER BY ticker ASC;"""
            ),
            (
                "Show average closing price and total volume by ticker",
                """SELECT m.ticker, ROUND(AVG(t.close_price), 2) AS avg_close, SUM(t.volume) AS total_volume
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   GROUP BY m.ticker ORDER BY avg_close DESC LIMIT 10;"""
            ),
            (
                "Which stocks had the biggest single-day price drops",
                """SELECT m.ticker, t.timestamp::date AS trade_date,
                          ROUND(t.close_price, 2) AS close_price,
                          ROUND(t.price_velocity, 2) AS daily_drop
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   ORDER BY t.price_velocity ASC LIMIT 10;"""
            ),
            (
                "Rank tickers by highest intraday price volatility swing",
                """SELECT m.ticker,
                          ROUND(AVG(t.high_price - t.low_price), 2) AS avg_daily_range,
                          ROUND(MAX(t.high_price - t.low_price), 2) AS max_daily_range
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   WHERE t.timestamp >= '2025-01-01'
                   GROUP BY m.ticker ORDER BY avg_daily_range DESC LIMIT 10;"""
            ),
            (
                "Show all-time high closing prices and dates for every stock",
                """SELECT DISTINCT ON (m.ticker) m.ticker, m.company_name,
                          ROUND(t.close_price, 2) AS all_time_high,
                          t.timestamp::date AS ath_date
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   ORDER BY m.ticker, t.close_price DESC;"""
            ),
            (
                "Which tickers have the highest trading volume in 2026",
                """SELECT m.ticker, ROUND(AVG(t.volume)) AS avg_daily_volume,
                          SUM(t.volume) AS total_2026_volume
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   WHERE t.timestamp >= '2026-01-01'
                   GROUP BY m.ticker ORDER BY total_2026_volume DESC LIMIT 10;"""
            ),
            (
                "Show latest closing prices and momentum for all assets",
                """SELECT DISTINCT ON (m.ticker) m.ticker,
                          t.timestamp::date AS latest_date,
                          ROUND(t.close_price, 2) AS latest_close,
                          ROUND(t.price_velocity, 2) AS latest_velocity
                   FROM price_velocity_ticks t JOIN asset_metadata m ON t.asset_id = m.asset_id
                   ORDER BY m.ticker, t.timestamp DESC;"""
            ),
        ]        
        conn = psycopg2.connect(**DB_CONFIG)
        try:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE market_analysis_cache;")
                for query_text, sql in templates:
                    vec_str = self._embed(query_text)
                    cur.execute(
                        """INSERT INTO market_analysis_cache 
                           (query_text, semantic_embedding, structured_sql_fallback, execution_route, confidence_score)
                           VALUES (%s, %s, %s, 'SQL_BYPASS', 1.0);""",
                        (query_text, vec_str, sql),
                    )
            conn.commit()
            print("✅ Seeded HNSW semantic cache.")
        finally:
            conn.close()

    def route(self, user_query: str) -> dict:
        """Evaluates Cosine Similarity and Relative Confidence Delta Gate."""
        vec_str = self._embed(user_query)
        sql = """
            SELECT query_text, structured_sql_fallback,
                   (1.0 - (semantic_embedding <=> %s::vector)) AS confidence
            FROM market_analysis_cache
            ORDER BY semantic_embedding <=> %s::vector
            LIMIT 2;
        """
        conn = psycopg2.connect(**DB_CONFIG)
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET hnsw.ef_search = 64;")
                cur.execute(sql, (vec_str, vec_str))
                matches = cur.fetchall()

            if not matches:
                return {"route": "AI_AGENT", "confidence": 0.0}

            top_conf = float(matches[0]["confidence"])
            delta = top_conf - float(matches[1]["confidence"]) if len(matches) > 1 else top_conf

            if top_conf >= self.confidence_threshold and delta >= self.delta_gate:
                return {
                    "route": "SQL_BYPASS",
                    "confidence": top_conf,
                    "delta": delta,
                    "sql": matches[0]["structured_sql_fallback"],
                }
            return {"route": "AI_AGENT", "confidence": top_conf, "delta": delta}
        finally:
            conn.close()

if __name__ == "__main__":
    router = SemanticRouter()
    router.seed_default_routes()
