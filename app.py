import os
import sqlite3
import math
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for

from dataset_generator import ensure_dataset_exists
from model import InventoryModelService

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "inventory_dataset.csv"
DB_PATH = BASE_DIR / "database.db"
STATIC_IMAGES_DIR = BASE_DIR / "static" / "images"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.config["SECRET_KEY"] = "predictive-inventory-restocking-secret"

model_service = InventoryModelService(base_dir=BASE_DIR)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                supplier TEXT NOT NULL,
                warehouse TEXT NOT NULL,
                current_stock REAL NOT NULL,
                minimum_stock REAL NOT NULL,
                maximum_stock REAL NOT NULL,
                average_daily_sales REAL NOT NULL,
                weekly_sales REAL NOT NULL,
                monthly_sales REAL NOT NULL,
                lead_time_days REAL NOT NULL,
                supplier_rating REAL NOT NULL,
                purchase_cost REAL NOT NULL,
                selling_price REAL NOT NULL,
                profit_margin REAL NOT NULL,
                season TEXT NOT NULL,
                promotion TEXT NOT NULL,
                demand_trend TEXT NOT NULL,
                customer_returns REAL NOT NULL,
                days_since_last_order REAL NOT NULL,
                inventory_turnover REAL NOT NULL,
                storage_cost REAL NOT NULL,
                expiry_days REAL NOT NULL,
                month INTEGER NOT NULL,
                unit TEXT NOT NULL,
                breakdown_hours REAL NOT NULL,
                maintenance_cost REAL NOT NULL,
                reorder_point REAL NOT NULL,
                service_level REAL NOT NULL,
                need_restock TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                recommendation TEXT NOT NULL
            )
            """
        )
    conn.close()


def ensure_product_columns():
    conn = get_db()
    columns = {row[1] for row in conn.execute("PRAGMA table_info(products)").fetchall()}
    updates = []
    if "unit" not in columns:
        updates.append("ALTER TABLE products ADD COLUMN unit TEXT")
    if "breakdown_hours" not in columns:
        updates.append("ALTER TABLE products ADD COLUMN breakdown_hours REAL")
    if "maintenance_cost" not in columns:
        updates.append("ALTER TABLE products ADD COLUMN maintenance_cost REAL")
    if "reorder_point" not in columns:
        updates.append("ALTER TABLE products ADD COLUMN reorder_point REAL")
    if "service_level" not in columns:
        updates.append("ALTER TABLE products ADD COLUMN service_level REAL")
    for statement in updates:
        conn.execute(statement)
    conn.commit()
    conn.close()


def seed_products_if_needed():
    conn = get_db()
    count = conn.execute("SELECT COUNT(*) AS count FROM products").fetchone()["count"]
    if count == 0:
        dataset = pd.read_csv(DATASET_PATH)
        sample = dataset.head(25).copy()
        for _, row in sample.iterrows():
            conn.execute(
                """
                INSERT INTO products (
                    product_name, category, supplier, warehouse, current_stock, minimum_stock,
                    maximum_stock, average_daily_sales, weekly_sales, monthly_sales,
                    lead_time_days, supplier_rating, purchase_cost, selling_price,
                    profit_margin, season, promotion, demand_trend, customer_returns,
                    days_since_last_order, inventory_turnover, storage_cost, expiry_days,
                    month, unit, breakdown_hours, maintenance_cost, reorder_point, service_level, need_restock
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["Product_Name"],
                    row["Category"],
                    row["Supplier"],
                    row["Warehouse"],
                    float(row["Current_Stock"]),
                    float(row["Minimum_Stock"]),
                    float(row["Maximum_Stock"]),
                    float(row["Average_Daily_Sales"]),
                    float(row["Weekly_Sales"]),
                    float(row["Monthly_Sales"]),
                    float(row["Lead_Time_Days"]),
                    float(row["Supplier_Rating"]),
                    float(row["Purchase_Cost"]),
                    float(row["Selling_Price"]),
                    float(row["Profit_Margin"]),
                    row["Season"],
                    row["Promotion"],
                    row["Demand_Trend"],
                    float(row["Customer_Returns"]),
                    float(row["Days_Since_Last_Order"]),
                    float(row["Inventory_Turnover"]),
                    float(row["Storage_Cost"]),
                    float(row["Expiry_Days"]),
                    int(row["Month"]),
                    row["Unit"],
                    float(row["Breakdown_Hours"]),
                    float(row["Maintenance_Cost"]),
                    float(row["Reorder_Point"]),
                    float(row["Service_Level"]),
                    row["Need_Restock"],
                ),
            )
        conn.commit()
    conn.close()


def ensure_app_ready():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    ensure_product_columns()
    ensure_dataset_exists(DATASET_PATH)
    seed_products_if_needed()
    model_service.ensure_model_ready(DATASET_PATH)


@app.before_request
def enforce_login():
    allowed_routes = {"login", "static", "api_train", "api_predict", "api_products", "api_dashboard", "api_history"}
    if request.path.startswith("/static/") or request.path in {"/login", "/logout"}:
        return None
    if request.path.startswith("/api/"):
        return None
    if not session.get("logged_in"):
        if request.endpoint not in allowed_routes:
            return redirect(url_for("login"))
    return None


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == "admin" and password == "admin123":
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
def index():
    return redirect(url_for("dashboard"))


@app.route("/dashboard")
def dashboard():
    ensure_app_ready()
    df = pd.read_csv(DATASET_PATH)
    conn = get_db()
    products = conn.execute("SELECT * FROM products ORDER BY id DESC LIMIT 12").fetchall()
    conn.close()

    total_products = int(len(df))
    need_restock = int((df["Need_Restock"] == "Yes").sum())
    healthy_stock = int((df["Need_Restock"] == "No").sum())
    average_stock = round(float(df["Current_Stock"].mean()), 1)
    inventory_value = round(float((df["Current_Stock"] * df["Selling_Price"]).sum()), 2)
    avg_breakdown = round(float(df["Breakdown_Hours"].mean()), 1)
    avg_maintenance = round(float(df["Maintenance_Cost"].mean()), 2)
    avg_service_level = round(float(df["Service_Level"].mean()), 1)

    alerts = []
    for item in products:
        if item["current_stock"] < item["minimum_stock"]:
            alerts.append(item)

    sales_chart = build_sales_chart(df)
    stock_chart = build_stock_chart(df)
    trend_chart = build_demand_chart(df)
    category_chart = build_category_chart(df)
    supplier_chart = build_supplier_chart(df)

    return render_template(
        "dashboard.html",
        total_products=total_products,
        need_restock=need_restock,
        healthy_stock=healthy_stock,
        average_stock=average_stock,
        inventory_value=inventory_value,
        avg_breakdown=avg_breakdown,
        avg_maintenance=avg_maintenance,
        avg_service_level=avg_service_level,
        alerts=alerts[:8],
        products=products,
        sales_chart=sales_chart,
        stock_chart=stock_chart,
        trend_chart=trend_chart,
        category_chart=category_chart,
        supplier_chart=supplier_chart,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    ensure_app_ready()
    form_data = {}
    result = None
    if request.method == "POST":
        form_data = {
            "current_stock": float(request.form.get("current_stock", 0)),
            "minimum_stock": float(request.form.get("minimum_stock", 0)),
            "maximum_stock": float(request.form.get("maximum_stock", 0)),
            "average_daily_sales": float(request.form.get("average_daily_sales", 0)),
            "lead_time_days": float(request.form.get("lead_time_days", 0)),
            "supplier_rating": float(request.form.get("supplier_rating", 0)),
            "season": request.form.get("season", "Spring"),
            "promotion": request.form.get("promotion", "No"),
            "demand_trend": request.form.get("demand_trend", "Stable"),
            "inventory_turnover": float(request.form.get("inventory_turnover", 0)),
            "storage_cost": float(request.form.get("storage_cost", 0)),
            "expiry_days": float(request.form.get("expiry_days", 0)),
            "month": int(request.form.get("month", datetime.now().month)),
            "unit": request.form.get("unit", "PCS"),
            "breakdown_hours": float(request.form.get("breakdown_hours", 0)),
            "maintenance_cost": float(request.form.get("maintenance_cost", 0)),
            "reorder_point": float(request.form.get("reorder_point", 0)),
            "service_level": float(request.form.get("service_level", 0)),
        }
        result = model_service.predict(form_data)
        conn = get_db()
        with conn:
            conn.execute(
                "INSERT INTO predictions (created_at, prediction, confidence, recommendation) VALUES (?, ?, ?, ?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), result["prediction"], result["confidence"], result["recommendation"]),
            )
        conn.close()
    return render_template("predict.html", result=result, form_data=form_data)


@app.route("/products", methods=["GET", "POST"])
def products():
    ensure_app_ready()
    if request.method == "POST":
        product_id = request.form.get("product_id")
        payload = {
            "product_name": request.form.get("product_name"),
            "category": request.form.get("category"),
            "supplier": request.form.get("supplier"),
            "warehouse": request.form.get("warehouse"),
            "current_stock": float(request.form.get("current_stock", 0)),
            "minimum_stock": float(request.form.get("minimum_stock", 0)),
            "maximum_stock": float(request.form.get("maximum_stock", 0)),
            "average_daily_sales": float(request.form.get("average_daily_sales", 0)),
            "weekly_sales": float(request.form.get("weekly_sales", 0)),
            "monthly_sales": float(request.form.get("monthly_sales", 0)),
            "lead_time_days": float(request.form.get("lead_time_days", 0)),
            "supplier_rating": float(request.form.get("supplier_rating", 0)),
            "purchase_cost": float(request.form.get("purchase_cost", 0)),
            "selling_price": float(request.form.get("selling_price", 0)),
            "profit_margin": float(request.form.get("profit_margin", 0)),
            "season": request.form.get("season", "Spring"),
            "promotion": request.form.get("promotion", "No"),
            "demand_trend": request.form.get("demand_trend", "Stable"),
            "customer_returns": float(request.form.get("customer_returns", 0)),
            "days_since_last_order": float(request.form.get("days_since_last_order", 0)),
            "inventory_turnover": float(request.form.get("inventory_turnover", 0)),
            "storage_cost": float(request.form.get("storage_cost", 0)),
            "expiry_days": float(request.form.get("expiry_days", 0)),
            "month": int(request.form.get("month", datetime.now().month)),
            "unit": request.form.get("unit", "PCS"),
            "breakdown_hours": float(request.form.get("breakdown_hours", 0)),
            "maintenance_cost": float(request.form.get("maintenance_cost", 0)),
            "reorder_point": float(request.form.get("reorder_point", 0)),
            "service_level": float(request.form.get("service_level", 0)),
            "need_restock": request.form.get("need_restock", "No"),
        }
        conn = get_db()
        with conn:
            if product_id:
                conn.execute(
                    """
                    UPDATE products SET product_name=?, category=?, supplier=?, warehouse=?, current_stock=?, minimum_stock=?, maximum_stock=?, average_daily_sales=?, weekly_sales=?, monthly_sales=?, lead_time_days=?, supplier_rating=?, purchase_cost=?, selling_price=?, profit_margin=?, season=?, promotion=?, demand_trend=?, customer_returns=?, days_since_last_order=?, inventory_turnover=?, storage_cost=?, expiry_days=?, month=?, unit=?, breakdown_hours=?, maintenance_cost=?, reorder_point=?, service_level=?, need_restock=? WHERE id=?
                    """,
                    (
                        payload["product_name"],
                        payload["category"],
                        payload["supplier"],
                        payload["warehouse"],
                        payload["current_stock"],
                        payload["minimum_stock"],
                        payload["maximum_stock"],
                        payload["average_daily_sales"],
                        payload["weekly_sales"],
                        payload["monthly_sales"],
                        payload["lead_time_days"],
                        payload["supplier_rating"],
                        payload["purchase_cost"],
                        payload["selling_price"],
                        payload["profit_margin"],
                        payload["season"],
                        payload["promotion"],
                        payload["demand_trend"],
                        payload["customer_returns"],
                        payload["days_since_last_order"],
                        payload["inventory_turnover"],
                        payload["storage_cost"],
                        payload["expiry_days"],
                        payload["month"],
                        payload["unit"],
                        payload["breakdown_hours"],
                        payload["maintenance_cost"],
                        payload["reorder_point"],
                        payload["service_level"],
                        payload["need_restock"],
                        int(product_id),
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO products (
                        product_name, category, supplier, warehouse, current_stock, minimum_stock,
                        maximum_stock, average_daily_sales, weekly_sales, monthly_sales,
                        lead_time_days, supplier_rating, purchase_cost, selling_price,
                        profit_margin, season, promotion, demand_trend, customer_returns,
                        days_since_last_order, inventory_turnover, storage_cost, expiry_days,
                        month, unit, breakdown_hours, maintenance_cost, reorder_point, service_level, need_restock
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["product_name"],
                        payload["category"],
                        payload["supplier"],
                        payload["warehouse"],
                        payload["current_stock"],
                        payload["minimum_stock"],
                        payload["maximum_stock"],
                        payload["average_daily_sales"],
                        payload["weekly_sales"],
                        payload["monthly_sales"],
                        payload["lead_time_days"],
                        payload["supplier_rating"],
                        payload["purchase_cost"],
                        payload["selling_price"],
                        payload["profit_margin"],
                        payload["season"],
                        payload["promotion"],
                        payload["demand_trend"],
                        payload["customer_returns"],
                        payload["days_since_last_order"],
                        payload["inventory_turnover"],
                        payload["storage_cost"],
                        payload["expiry_days"],
                        payload["month"],
                        payload["unit"],
                        payload["breakdown_hours"],
                        payload["maintenance_cost"],
                        payload["reorder_point"],
                        payload["service_level"],
                        payload["need_restock"],
                    ),
                )
        conn.close()
        return redirect(url_for("products"))

    search = request.args.get("search", "")
    category = request.args.get("category", "")
    supplier = request.args.get("supplier", "")
    page = max(int(request.args.get("page", 1)), 1)
    per_page = 10

    conn = get_db()
    query = "SELECT * FROM products WHERE 1=1"
    params = []
    if search:
        query += " AND (product_name LIKE ? OR category LIKE ? OR supplier LIKE ?)"
        pattern = f"%{search}%"
        params.extend([pattern, pattern, pattern])
    if category:
        query += " AND category = ?"
        params.append(category)
    if supplier:
        query += " AND supplier = ?"
        params.append(supplier)
    query += " ORDER BY id DESC"
    rows = conn.execute(query, params).fetchall()
    total_items = len(rows)
    total_pages = max(1, math.ceil(total_items / per_page))
    page = min(page, total_pages)
    start = (page - 1) * per_page
    end = start + per_page
    products_page = rows[start:end]
    conn.close()

    categories = [row["category"] for row in get_db().execute("SELECT DISTINCT category FROM products ORDER BY category").fetchall()]
    suppliers = [row["supplier"] for row in get_db().execute("SELECT DISTINCT supplier FROM products ORDER BY supplier").fetchall()]
    get_db().close()

    edit_product = None
    edit_id = request.args.get("edit_id")
    if edit_id:
        conn = get_db()
        edit_product = conn.execute("SELECT * FROM products WHERE id = ?", (int(edit_id),)).fetchone()
        conn.close()

    return render_template(
        "products.html",
        products=products_page,
        page=page,
        total_pages=total_pages,
        search=search,
        category=category,
        supplier=supplier,
        categories=categories,
        suppliers=suppliers,
        edit_product=edit_product,
    )


@app.route("/products/delete/<int:product_id>")
def delete_product(product_id):
    conn = get_db()
    with conn:
        conn.execute("DELETE FROM products WHERE id = ?", (product_id,))
    conn.close()
    return redirect(url_for("products"))


@app.route("/reports")
def reports():
    ensure_app_ready()
    conn = get_db()
    products = conn.execute("SELECT * FROM products ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("reports.html", products=products)


@app.route("/reports/<export_type>")
def export_reports(export_type):
    ensure_app_ready()
    conn = get_db()
    products = conn.execute("SELECT * FROM products ORDER BY id DESC").fetchall()
    conn.close()

    records = [dict(row) for row in products]
    df = pd.DataFrame(records)

    if export_type == "csv":
        output_path = BASE_DIR / "reports" / "inventory_report.csv"
        output_path.parent.mkdir(exist_ok=True)
        df.to_csv(output_path, index=False)
        return send_file(output_path, as_attachment=True, download_name="inventory_report.csv")

    if export_type == "excel":
        output_path = BASE_DIR / "reports" / "inventory_report.xlsx"
        output_path.parent.mkdir(exist_ok=True)
        df.to_excel(output_path, index=False)
        return send_file(output_path, as_attachment=True, download_name="inventory_report.xlsx")

    if export_type == "pdf":
        from fpdf import FPDF

        output_path = BASE_DIR / "reports" / "inventory_report.pdf"
        output_path.parent.mkdir(exist_ok=True)
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(200, 10, txt="Predictive Inventory Restocking System Report", ln=1, align="C")
        pdf.ln(5)
        for row in products[:15]:
            pdf.multi_cell(0, 6, f"{row['id']} | {row['product_name']} | Stock: {row['current_stock']} | Restock: {row['need_restock']}")
        pdf.output(str(output_path))
        return send_file(output_path, as_attachment=True, download_name="inventory_report.pdf")

    return redirect(url_for("reports"))


@app.route("/operations", methods=["GET", "POST"])
def operations():
    ensure_app_ready()
    result = None
    if request.method == "POST":
        form_data = {
            "current_stock": float(request.form.get("current_stock", 0)),
            "minimum_stock": float(request.form.get("minimum_stock", 0)),
            "maximum_stock": float(request.form.get("maximum_stock", 0)),
            "average_daily_sales": float(request.form.get("average_daily_sales", 0)),
            "lead_time_days": float(request.form.get("lead_time_days", 0)),
            "supplier_rating": float(request.form.get("supplier_rating", 0)),
            "season": request.form.get("season", "Spring"),
            "promotion": request.form.get("promotion", "No"),
            "demand_trend": request.form.get("demand_trend", "Stable"),
            "inventory_turnover": float(request.form.get("inventory_turnover", 0)),
            "storage_cost": float(request.form.get("storage_cost", 0)),
            "expiry_days": float(request.form.get("expiry_days", 0)),
            "month": int(request.form.get("month", datetime.now().month)),
            "unit": request.form.get("unit", "PCS"),
            "breakdown_hours": float(request.form.get("breakdown_hours", 0)),
            "maintenance_cost": float(request.form.get("maintenance_cost", 0)),
            "reorder_point": float(request.form.get("reorder_point", 0)),
            "service_level": float(request.form.get("service_level", 0)),
        }
        result = model_service.predict(form_data)
    return render_template("operations.html", result=result)


@app.route("/history")
def history():
    ensure_app_ready()
    conn = get_db()
    rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 50").fetchall()
    conn.close()
    return render_template("history.html", history=rows)


@app.route("/model-evaluation")
def model_evaluation():
    ensure_app_ready()
    metrics = model_service.load_metrics()
    feature_importance = model_service.load_feature_importance()
    return render_template(
        "evaluation.html",
        metrics=metrics,
        feature_importance=feature_importance,
        confusion_matrix_path="/static/images/confusion_matrix.png",
        roc_curve_path="/static/images/roc_curve.png",
    )


@app.route("/api/train")
def api_train():
    ensure_app_ready()
    result = model_service.train_and_save_model(DATASET_PATH)
    return jsonify(result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    ensure_app_ready()
    payload = request.get_json(silent=True) or request.form.to_dict()
    payload = {k: (float(v) if str(v).replace('.', '', 1).isdigit() else v) for k, v in payload.items()}
    result = model_service.predict(payload)
    return jsonify(result)


@app.route("/api/products")
def api_products():
    ensure_app_ready()
    conn = get_db()
    rows = conn.execute("SELECT * FROM products ORDER BY id DESC LIMIT 50").fetchall()
    conn.close()
    return jsonify([dict(row) for row in rows])


@app.route("/api/dashboard")
def api_dashboard():
    ensure_app_ready()
    df = pd.read_csv(DATASET_PATH)
    return jsonify(
        {
            "total_products": int(len(df)),
            "need_restock": int((df["Need_Restock"] == "Yes").sum()),
            "healthy_stock": int((df["Need_Restock"] == "No").sum()),
            "average_stock": round(float(df["Current_Stock"].mean()), 1),
            "inventory_value": round(float((df["Current_Stock"] * df["Selling_Price"]).sum()), 2),
        }
    )


@app.route("/api/history")
def api_history():
    ensure_app_ready()
    conn = get_db()
    rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 50").fetchall()
    conn.close()
    return jsonify([dict(row) for row in rows])


def build_sales_chart(df):
    monthly = df.groupby("Month")["Monthly_Sales"].mean().reset_index()
    fig = px.bar(monthly, x="Month", y="Monthly_Sales", title="Monthly Sales Trend", color_discrete_sequence=["#4f8cff"])
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def build_stock_chart(df):
    fig = px.histogram(df, x="Current_Stock", nbins=20, title="Stock Distribution", color_discrete_sequence=["#00b894"])
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def build_demand_chart(df):
    trend_counts = df.groupby("Demand_Trend").size().reset_index(name="count")
    fig = px.pie(trend_counts, values="count", names="Demand_Trend", title="Demand Trend")
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def build_category_chart(df):
    category_stock = df.groupby("Category")["Current_Stock"].sum().reset_index().sort_values("Current_Stock", ascending=False)
    fig = px.bar(category_stock, x="Category", y="Current_Stock", title="Category-wise Stock", color_discrete_sequence=["#ff7f50"])
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def build_supplier_chart(df):
    supplier_perf = df.groupby("Supplier")["Supplier_Rating"].mean().reset_index().sort_values("Supplier_Rating", ascending=False)
    fig = go.Figure(data=[go.Bar(x=supplier_perf["Supplier"], y=supplier_perf["Supplier_Rating"], marker_color="#6c5ce7")])
    fig.update_layout(title="Supplier Performance", template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


if __name__ == "__main__":
    ensure_app_ready()
    app.run(host="0.0.0.0", port=5000, debug=True)
