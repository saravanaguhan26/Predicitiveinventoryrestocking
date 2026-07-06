import os
import random
from pathlib import Path

import numpy as np
import pandas as pd


class DatasetGenerator:
    def __init__(self, output_path: str | Path):
        self.output_path = Path(output_path)

    def generate(self, rows: int = 6000) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        products = []
        categories = ["Electronics", "Apparel", "Home", "Auto", "Food", "Pharma", "Office"]
        suppliers = ["Northwind Supply", "BluePeak Logistics", "Metro Parts", "Apex Traders", "Prime Goods", "Sterling Warehousing"]
        warehouses = ["WH-01", "WH-02", "WH-03", "WH-04"]
        seasons = ["Spring", "Summer", "Autumn", "Winter"]
        promotions = ["No", "Yes"]
        demand_trends = ["Stable", "Increasing", "Declining"]
        units = ["PCS", "BOX", "KG", "LTR", "SET"]

        for idx in range(1, rows + 1):
            current_stock = int(rng.integers(10, 501))
            min_stock = int(rng.integers(20, 81))
            max_stock = int(max(min_stock + 50, current_stock + rng.integers(50, 180)))
            avg_daily_sales = float(round(rng.uniform(1, 35), 2))
            weekly_sales = float(round(avg_daily_sales * 7 * rng.uniform(0.9, 1.2), 2))
            monthly_sales = float(round(avg_daily_sales * 30 * rng.uniform(0.8, 1.15), 2))
            lead_time = int(rng.integers(1, 31))
            supplier_rating = float(round(rng.uniform(1.0, 5.0), 2))
            purchase_cost = float(round(rng.uniform(15, 400), 2))
            selling_price = float(round(purchase_cost * rng.uniform(1.2, 2.2), 2))
            profit_margin = float(round(((selling_price - purchase_cost) / selling_price) * 100, 2))
            season = random.choice(seasons)
            promotion = random.choice(promotions)
            demand_trend = random.choice(demand_trends)
            customer_returns = float(round(rng.uniform(0.0, 8.0), 2))
            days_since_last_order = int(rng.integers(1, 60))
            inventory_turnover = float(round(rng.uniform(1.0, 8.0), 2))
            storage_cost = float(round(rng.uniform(0.5, 25.0), 2))
            expiry_days = int(rng.integers(10, 365))
            month = int(rng.integers(1, 13))
            unit = random.choice(units)
            breakdown_hours = float(round(rng.uniform(0.5, 24.0), 2))
            maintenance_cost = float(round(rng.uniform(100, 1800), 2))
            reorder_point = float(round(min_stock * rng.uniform(0.8, 1.4), 2))
            service_level = float(round(rng.uniform(0.75, 0.99), 2))

            risk_score = (
                (max_stock - current_stock) / max_stock * 100
                + avg_daily_sales * 0.8
                + lead_time * 0.5
                - supplier_rating * 2
                + (customer_returns * 1.5)
                + (storage_cost * 0.4)
                + (expiry_days / 60)
            )
            if demand_trend == "Increasing":
                risk_score += 12
            elif demand_trend == "Declining":
                risk_score -= 5
            if promotion == "Yes":
                risk_score += 6
            if current_stock < min_stock:
                risk_score += 20
            if lead_time > 14:
                risk_score += 10
            if supplier_rating < 3:
                risk_score += 8
            if expiry_days < 40:
                risk_score += 8

            need_restock = "Yes" if risk_score > 45 else "No"

            products.append(
                {
                    "Product_ID": idx,
                    "Product_Name": f"Product_{idx}",
                    "Category": random.choice(categories),
                    "Supplier": random.choice(suppliers),
                    "Warehouse": random.choice(warehouses),
                    "Current_Stock": current_stock,
                    "Minimum_Stock": min_stock,
                    "Maximum_Stock": max_stock,
                    "Average_Daily_Sales": avg_daily_sales,
                    "Weekly_Sales": weekly_sales,
                    "Monthly_Sales": monthly_sales,
                    "Lead_Time_Days": lead_time,
                    "Supplier_Rating": supplier_rating,
                    "Purchase_Cost": purchase_cost,
                    "Selling_Price": selling_price,
                    "Profit_Margin": profit_margin,
                    "Season": season,
                    "Promotion": promotion,
                    "Demand_Trend": demand_trend,
                    "Customer_Returns": customer_returns,
                    "Days_Since_Last_Order": days_since_last_order,
                    "Inventory_Turnover": inventory_turnover,
                    "Storage_Cost": storage_cost,
                    "Expiry_Days": expiry_days,
                    "Month": month,
                    "Unit": unit,
                    "Breakdown_Hours": breakdown_hours,
                    "Maintenance_Cost": maintenance_cost,
                    "Reorder_Point": reorder_point,
                    "Service_Level": service_level,
                    "Need_Restock": need_restock,
                }
            )

        df = pd.DataFrame(products)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_path, index=False)
        return df


def ensure_dataset_exists(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    required_columns = [
        "Product_ID", "Product_Name", "Category", "Supplier", "Warehouse", "Current_Stock",
        "Minimum_Stock", "Maximum_Stock", "Average_Daily_Sales", "Weekly_Sales", "Monthly_Sales",
        "Lead_Time_Days", "Supplier_Rating", "Purchase_Cost", "Selling_Price", "Profit_Margin",
        "Season", "Promotion", "Demand_Trend", "Customer_Returns", "Days_Since_Last_Order",
        "Inventory_Turnover", "Storage_Cost", "Expiry_Days", "Month", "Unit", "Breakdown_Hours",
        "Maintenance_Cost", "Reorder_Point", "Service_Level", "Need_Restock"
    ]
    if not path.exists() or not pd.read_csv(path).columns.tolist() == required_columns:
        generator = DatasetGenerator(path)
        return generator.generate()
    return pd.read_csv(path)
