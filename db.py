import os
import mysql.connector
from dotenv import load_dotenv
from telemetry.latency import log_step

load_dotenv()

def get_connection(include_db: bool = True):
    cfg = {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
    }
    if include_db:
        cfg["database"] = os.getenv("MYSQL_DATABASE", "rag_telemetry_db")
    return mysql.connector.connect(**cfg)


def init_db():
    db_name = os.getenv("MYSQL_DATABASE", "rag_telemetry_db")
    try:
        conn = get_connection(include_db=False)
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}`")
        conn.commit()
        cur.close()
        conn.close()

        conn = get_connection(include_db=True)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS query_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                mode VARCHAR(50),
                model VARCHAR(100),
                query_text TEXT,
                answer_text LONGTEXT,
                latency_ms FLOAT,
                ttft_ms FLOAT,
                tps FLOAT,
                throughput FLOAT,
                input_tokens INT,
                output_tokens INT,
                cost_usd DOUBLE,
                cost_inr DOUBLE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        cur.close()
        conn.close()
        log_step("db.py", "init_db", "MySQL initialized successfully")
    except Exception as e:
        log_step("db.py", "init_db", "MySQL init skipped/error", extra=str(e), status="WARN")


def save_query_log(record: dict):
    try:
        conn = get_connection(include_db=True)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO query_logs (
                mode, model, query_text, answer_text, latency_ms, ttft_ms,
                tps, throughput, input_tokens, output_tokens, cost_usd, cost_inr
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            record.get("mode"),
            record.get("model"),
            record.get("query"),
            record.get("answer"),
            record.get("latency_ms", 0.0),
            record.get("ttft_ms", 0.0),
            record.get("tps", 0.0),
            record.get("throughput", 0.0),
            record.get("input_tokens", 0),
            record.get("output_tokens", 0),
            record.get("cost_usd", 0.0),
            record.get("cost_inr", 0.0),
        ))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        log_step("db.py", "save_query_log", "MySQL insert failed", extra=str(e), status="WARN")