import sqlite3
from typing import Dict, Any, List

DB_PATH = "omni_retail.db"

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Creates tables and seeds realistic multi-branch retail data."""
    conn = get_connection()
    cursor = conn.cursor()

    # 1. Products Catalog
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS products (
        sku TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        brand TEXT NOT NULL,
        category TEXT NOT NULL,
        mrp REAL NOT NULL,
        selling_price REAL NOT NULL,
        specs TEXT
    )
    """)

    # 2. Multi-Branch Stock Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS inventory (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sku TEXT NOT NULL,
        branch_name TEXT NOT NULL,
        stock_qty INTEGER NOT NULL,
        FOREIGN KEY (sku) REFERENCES products (sku)
    )
    """)

    # 3. Bank & NBFC EMI Schemes
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS emi_schemes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        provider TEXT NOT NULL,
        tenure_months INTEGER NOT NULL,
        interest_rate REAL NOT NULL,
        min_order_value REAL NOT NULL,
        processing_fee REAL NOT NULL
    )
    """)

    # Clear existing seed data to make init_db idempotent
    cursor.execute("DELETE FROM inventory")
    cursor.execute("DELETE FROM products")
    cursor.execute("DELETE FROM emi_schemes")

    products_data = [
        ("VIV-V40-256", "Vivo V40 5G (8GB/256GB)", "Vivo", "Smartphone", 39999, 34999, "50MP ZEISS Camera, 5500mAh Battery, IP68"),
        ("SAM-S24-256", "Samsung Galaxy S24 5G (8GB/256GB)", "Samsung", "Smartphone", 79999, 67999, "Dynamic AMOLED 2X, Galaxy AI, Snapdragon/Exynos"),
        ("ONE-12R-256", "OnePlus 12R 5G (16GB/256GB)", "OnePlus", "Smartphone", 45999, 42999, "Snapdragon 8 Gen 2, 100W SUPERVOOC, 120Hz ProXDR"),
        ("LG-260L-FRG", "LG 260L 3-Star Frost Free Refrigerator", "LG", "Home Appliance", 32990, 27490, "Smart Inverter Compressor, Convertible, Auto Smart Connect"),
        ("SON-55X75-TV", "Sony Bravia 55-inch 4K Ultra HD Smart LED TV", "Sony", "Home Appliance", 74900, 56990, "X1 4K Processor, Google TV, Dolby Audio")
    ]
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", products_data)

    inventory_data = [
        ("VIV-V40-256", "Main Road Branch", 4),
        ("VIV-V40-256", "Market Branch", 0),
        ("SAM-S24-256", "Main Road Branch", 1),
        ("SAM-S24-256", "Market Branch", 3),
        ("ONE-12R-256", "Main Road Branch", 2),
        ("ONE-12R-256", "Market Branch", 2),
        ("LG-260L-FRG", "Main Road Branch", 0),
        ("LG-260L-FRG", "Market Branch", 5),
        ("SON-55X75-TV", "Main Road Branch", 2),
        ("SON-55X75-TV", "Market Branch", 1)
    ]
    cursor.executemany("INSERT INTO inventory (sku, branch_name, stock_qty) VALUES (?, ?, ?)", inventory_data)

    emi_data = [
        ("Bajaj Finserv", 6, 0.0, 15000, 499),
        ("Bajaj Finserv", 9, 0.0, 25000, 699),
        ("HDFC Bank Credit Card", 6, 0.0, 10000, 199),
        ("HDFC Bank Credit Card", 12, 14.0, 20000, 299),
        ("IDFC First Bank", 8, 0.0, 15000, 599)
    ]
    cursor.executemany(
        "INSERT INTO emi_schemes (provider, tenure_months, interest_rate, min_order_value, processing_fee) VALUES (?, ?, ?, ?, ?)",
        emi_data
    )

    conn.commit()
    conn.close()
    print("Database initialized and seeded successfully.")



def calculate_emi_options(product_price: float) -> Dict[str, Any]:
    """Calculates exact monthly EMI installments based on active store schemes."""
    conn = get_connection()
    cursor = conn.cursor()

    schemes = cursor.execute(
        "SELECT * FROM emi_schemes WHERE min_order_value <= ?",
        (product_price,)
    ).fetchall()
    conn.close()

    options = []
    for s in schemes:
        months = s["tenure_months"]
        annual_rate = s["interest_rate"]

        if annual_rate == 0.0:
            monthly_emi = round(product_price / months, 2)
            total_payable = round(product_price + s["processing_fee"], 2)
        else:
            r = (annual_rate / 12) / 100
            monthly_emi = round((product_price * r * ((1 + r) ** months)) / (((1 + r) ** months) - 1), 2)
            total_payable = round((monthly_emi * months) + s["processing_fee"], 2)

        options.append({
            "provider": s["provider"],
            "tenure_months": months,
            "interest_rate": f"{annual_rate}% ({'No-Cost EMI' if annual_rate == 0 else 'Standard EMI'})",
            "monthly_emi": monthly_emi,
            "processing_fee": s["processing_fee"],
            "total_payable": total_payable
        })

    return {"product_price": product_price, "emi_options": options}
def check_store_inventory(product_keyword: str) -> Dict[str, Any]:
    """Deterministic lookup with synonym & token matching for product pricing and branch stock."""
    conn = get_connection()
    cursor = conn.cursor()

    synonyms = {"fridge": "refrigerator", "tv": "tv", "mobile": "5g", "phone": "5g"}
    raw_tokens = [t.strip().lower() for t in product_keyword.split() if len(t.strip()) > 1]
    tokens = [synonyms.get(t, t) for t in raw_tokens]

    if not tokens:
        conn.close()
        return {"found": False, "message": "Empty search keyword."}

    where_clauses = ["(LOWER(p.name) LIKE ? OR LOWER(p.brand) LIKE ? OR LOWER(p.sku) LIKE ?)" for _ in tokens]
    params = []
    for t in tokens:
        pat = f"%{t}%"
        params.extend([pat, pat, pat])

    query = f"""
    SELECT p.sku, p.name, p.brand, p.mrp, p.selling_price, p.specs,
           i.branch_name, i.stock_qty
    FROM products p
    JOIN inventory i ON p.sku = i.sku
    WHERE {' AND '.join(where_clauses)}
    """
    rows = cursor.execute(query, params).fetchall()
    conn.close()

    if not rows:
        return {"found": False, "message": f"No matching products found for '{product_keyword}'."}

    grouped: Dict[str, Any] = {}
    for r in rows:
        sku = r["sku"]
        if sku not in grouped:
            grouped[sku] = {
                "sku": sku,
                "name": r["name"],
                "brand": r["brand"],
                "mrp": r["mrp"],
                "price": r["selling_price"],
                "specs": r["specs"],
                "branches": []
            }
        grouped[sku]["branches"].append({
            "branch": r["branch_name"],
            "stock_qty": r["stock_qty"],
            "status": "In Stock" if r["stock_qty"] > 0 else "Out of Stock"
        })

    return {"found": True, "inventory": list(grouped.values())}
if __name__ == "__main__":
    init_db()
    print("\n--- Testing Inventory Lookup ---")
    print(check_store_inventory("Vivo V40"))
    print("\n--- Testing EMI Calculation ---")
    print(calculate_emi_options(34999))