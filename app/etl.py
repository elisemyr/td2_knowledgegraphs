# elt.py
import os
import time
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd
import psycopg2
from psycopg2.extras import RealDictCursor
from neo4j import GraphDatabase, Driver, Session


# ----------------------------
# Helpers: Neo4j
# ----------------------------
def run_cypher(session: Session, query: str, params: Optional[dict] = None) -> None:
    """
    Executes a single Cypher query with optional parameters.
    """
    session.run(query, params or {})


def _split_cypher_statements(text: str) -> List[str]:
    """
    Very small splitter: splits on ';' line ends, ignoring empty/comment lines.
    (Good enough for schema files made of simple DDL / CALL statements.)
    """
    buf, stmts = [], []
    for line in text.splitlines():
        # strip comments starting with // or #
        l = line.strip()
        if not l or l.startswith("//") or l.startswith("#"):
            continue
        buf.append(line)
        if l.endswith(";"):
            stmts.append("\n".join(buf).rstrip(" ;\n\r\t"))
            buf = []
    if buf:
        stmts.append("\n".join(buf).rstrip(" ;\n\r\t"))
    return stmts


def run_cypher_file(session: Session, file_path: Path) -> None:
    """
    Executes multiple Cypher statements from a .cypher file.
    Statements are split on ';' at end-of-line.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    for stmt in _split_cypher_statements(text):
        if stmt:
            session.run(stmt)


# ----------------------------
# Helpers: batching
# ----------------------------
def chunk(df: pd.DataFrame, size: int) -> Iterable[pd.DataFrame]:
    """
    Splits a DataFrame into chunks of at most `size` rows.
    """
    n = len(df)
    for start in range(0, n, size):
        yield df.iloc[start : start + size].copy()


# ----------------------------
# Wait-for dependencies
# ----------------------------
def wait_for_neo4j(driver: Driver, timeout: int = 120, interval: float = 2.0) -> None:
    """
    Waits for Neo4j to be ready by attempting a connectivity check.
    """
    deadline = time.time() + timeout
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            driver.verify_connectivity()
            # one tiny sanity query
            with driver.session() as s:
                s.run("RETURN 1").consume()
            return
        except Exception as e:  # neo4j might not be up yet
            last_err = e
            time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for Neo4j. Last error: {last_err}")


def wait_for_postgres(
    dsn: str, timeout: int = 120, interval: float = 2.0
) -> None:
    """
    Waits for PostgreSQL to be ready by connecting and running SELECT 1.
    """
    deadline = time.time() + timeout
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
            return
        except Exception as e:
            last_err = e
            time.sleep(interval)
    raise TimeoutError(f"Timed out waiting for Postgres. Last error: {last_err}")


# ----------------------------
# ETL
# ----------------------------
def etl():
    """
    Main ETL function that migrates data from PostgreSQL to Neo4j.
    
    This function performs the complete Extract, Transform, Load process:
    1. Waits for both databases to be ready
    2. Sets up Neo4j schema using queries.cypher file
    3. Extracts data from PostgreSQL tables
    4. Transforms relational data into graph format
    5. Loads data into Neo4j with appropriate relationships
    
    The process creates the following graph structure:
    - Category nodes with name properties
    - Product nodes linked to categories via IN_CATEGORY relationships
    - Customer nodes with name and join_date properties
    - Order nodes linked to customers via PLACED relationships
    - Order-Product relationships via CONTAINS with quantity properties
    - Dynamic event relationships between customers and products
    """
    # Ensure dependencies are ready (useful when running in docker-compose)
    # --- Postgres DSN (works with docker compose networking: host is service name) ---
    pg_user = os.getenv("POSTGRES_USER", os.getenv("PGUSER", "postgres"))
    pg_pwd = os.getenv("POSTGRES_PASSWORD", os.getenv("PGPASSWORD", "postgres"))
    pg_db = os.getenv("POSTGRES_DB", os.getenv("PGDATABASE", "shop"))
    pg_host = os.getenv("POSTGRES_HOST", "postgres")
    pg_port = os.getenv("POSTGRES_PORT", "5432")
    pg_dsn = f"dbname={pg_db} user={pg_user} password={pg_pwd} host={pg_host} port={pg_port}"

    # --- Neo4j connection (bolt url + creds) ---
    neo4j_url = os.getenv("NEO4J_URL", "bolt://neo4j:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_pwd  = os.getenv("NEO4J_PASSWORD", "test")

    wait_for_postgres(pg_dsn)
    driver = GraphDatabase.driver(neo4j_url, auth=(neo4j_user, neo4j_pwd))
    try:
        wait_for_neo4j(driver)
        # Get path to your Cypher schema file
        queries_path = Path(__file__).with_name("queries.cypher")

        # 2) Apply schema / constraints / indexes
        if queries_path.exists():
            with driver.session() as s:
                run_cypher_file(s, queries_path)

        # 3) Extract from Postgres
        with psycopg2.connect(pg_dsn) as conn:
            categories = pd.read_sql(
                "SELECT id, name FROM categories ORDER BY id", conn
            )
            products = pd.read_sql(
                "SELECT id, name, category_id FROM products ORDER BY id", conn
            )
            customers = pd.read_sql(
                "SELECT id, name, join_date FROM customers ORDER BY id", conn
            )
            orders = pd.read_sql(
    "SELECT id, customer_id, ts AS created_at FROM orders ORDER BY id", conn
)

            order_items = pd.read_sql(
                "SELECT order_id, product_id, quantity FROM order_items ORDER BY order_id, product_id",
                conn,
            )

        # 4) Transform: (mostly identity here; we ensure types)
        # (If needed, parse dates or coerce dtypes.)
        if "join_date" in customers.columns:
            customers["join_date"] = pd.to_datetime(customers["join_date"], errors="coerce")

        # 5) Load into Neo4j (batched)
        BATCH = int(os.getenv("BATCH_SIZE", "1000"))
        with driver.session() as s:
            # Categories
            for df in chunk(categories, BATCH):
                run_cypher(
                    s,
                    """
                    UNWIND $rows AS row
                    MERGE (c:Category {id: row.id})
                    SET c.name = row.name
                    """,
                    {"rows": df.to_dict("records")},
                )

            # Products + relation to Category
            for df in chunk(products, BATCH):
                run_cypher(
                    s,
                    """
                    UNWIND $rows AS row
                    MERGE (p:Product {id: row.id})
                    SET p.name = row.name
                    WITH row, p
                    MATCH (c:Category {id: row.category_id})
                    MERGE (p)-[:IN_CATEGORY]->(c)
                    """,
                    {"rows": df.to_dict("records")},
                )

            # Customers
            for df in chunk(customers, BATCH):
                run_cypher(
                    s,
                    """
                    UNWIND $rows AS row
                    MERGE (u:Customer {id: row.id})
                    SET u.name = row.name,
                        u.join_date = coalesce(toString(row.join_date), row.join_date)
                    """,
                    {"rows": df.to_dict("records")},
                )

            # Orders + PLACED
            for df in chunk(orders, BATCH):
                run_cypher(
                    s,
                    """
                    UNWIND $rows AS row
                    MERGE (o:Order {id: row.id})
                    SET o.created_at = coalesce(toString(row.created_at), row.created_at)
                    WITH row, o
                    MATCH (u:Customer {id: row.customer_id})
                    MERGE (u)-[:PLACED]->(o)
                    """,
                    {"rows": df.to_dict("records")},
                )

            # CONTAINS (Order -> Product) with quantity
            for df in chunk(order_items, BATCH):
                run_cypher(
                    s,
                    """
                    UNWIND $rows AS row
                    MATCH (o:Order {id: row.order_id})
                    MATCH (p:Product {id: row.product_id})
                    MERGE (o)-[r:CONTAINS]->(p)
                    SET r.quantity = row.quantity
                    """,
                    {"rows": df.to_dict("records")},
                )

            # Optional: dynamic event relationship (Customer -> Product)
            # Example: when a customer placed an order containing a product
            run_cypher(
                s,
                """
                MATCH (u:Customer)-[:PLACED]->(o:Order)-[:CONTAINS]->(p:Product)
                MERGE (u)-[r:INTERACTED_WITH]->(p)
                ON CREATE SET r.first_seen = timestamp()
                """,
            )

    finally:
        driver.close()


# Allow running as a script inside the container:
if __name__ == "__main__":
    etl()
