import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

warnings.filterwarnings("ignore")


class InventoryModelService:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.model_path = self.base_dir / "model.pkl"
        self.metrics_path = self.base_dir / "model_metrics.json"
        self.feature_importance_path = self.base_dir / "feature_importance.json"
        self.images_dir = self.base_dir / "static" / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def _load_dataset(self, dataset_path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(dataset_path)
        df = df.copy()
        df["Need_Restock"] = df["Need_Restock"].map({"Yes": 1, "No": 0})
        return df

    def ensure_model_ready(self, dataset_path: str | Path):
        if not self.model_path.exists():
            self.train_and_save_model(dataset_path)

    def train_and_save_model(self, dataset_path: str | Path):
        df = self._load_dataset(dataset_path)
        feature_columns = [
            "Current_Stock", "Minimum_Stock", "Maximum_Stock", "Average_Daily_Sales", "Lead_Time_Days",
            "Supplier_Rating", "Season", "Promotion", "Demand_Trend", "Inventory_Turnover",
            "Storage_Cost", "Expiry_Days", "Month"
        ]
        X = df[feature_columns]
        y = df["Need_Restock"]

        categorical_features = ["Season", "Promotion", "Demand_Trend", "Unit"]
        numeric_features = [col for col in feature_columns if col not in categorical_features]
        preprocessor = ColumnTransformer([
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ])

        models = {
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        }
        if xgb is not None:
            models["XGBoost"] = xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1, random_state=42)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        results = []
        best_model = None
        best_score = -1
        best_name = ""

        for name, model in models.items():
            pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            accuracy = accuracy_score(y_test, preds)
            precision = precision_score(y_test, preds, zero_division=0)
            recall = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            cm = confusion_matrix(y_test, preds)
            roc_auc = roc_auc_score(y_test, preds)
            results.append({
                "name": name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(roc_auc), 4),
                "confusion_matrix": cm.tolist(),
            })
            if accuracy > best_score:
                best_score = accuracy
                best_model = pipeline
                best_name = name

        self._save_metrics(results, best_name)
        self._save_model(best_model, best_name)
        self._save_feature_importance(best_model, preprocessor, feature_columns)
        self._plot_confusion_matrix(results, best_name)
        self._plot_roc_curve(models, X_train, X_test, y_train, y_test, preprocessor)
        return {"message": "Training completed", "best_model": best_name, "results": results}

    def _save_metrics(self, results, best_name):
        metrics = {
            "models": results,
            "best_model": best_name,
            "generated_at": pd.Timestamp.now().isoformat(),
        }
        with open(self.metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    def _save_model(self, model, best_name):
        payload = {"model": model, "best_name": best_name}
        with open(self.model_path, "wb") as handle:
            pickle.dump(payload, handle)

    def _save_feature_importance(self, model, preprocessor, feature_columns):
        feature_names = list(feature_columns)
        try:
            model_steps = model.named_steps["model"]
            if hasattr(model_steps, "feature_importances_"):
                importances = model_steps.feature_importances_
                names = feature_names
                importance_pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:10]
            else:
                importance_pairs = []
        except Exception:
            importance_pairs = []

        with open(self.feature_importance_path, "w", encoding="utf-8") as f:
            json.dump({"features": importance_pairs}, f, indent=2)

    def _plot_confusion_matrix(self, results, best_name):
        cm = np.array(results[0]["confusion_matrix"])
        plt.figure(figsize=(4, 3))
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.title(f"Confusion Matrix - {best_name}")
        plt.colorbar()
        plt.xticks([0, 1], ["No", "Yes"])
        plt.yticks([0, 1], ["No", "Yes"])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, cm[i, j], ha="center", va="center")
        plt.tight_layout()
        plt.savefig(self.images_dir / "confusion_matrix.png")
        plt.close()

    def _plot_roc_curve(self, models, X_train, X_test, y_train, y_test, preprocessor):
        plt.figure(figsize=(5, 4))
        for name, model in models.items():
            pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
            pipeline.fit(X_train, y_train)
            if hasattr(model, "predict_proba"):
                probs = pipeline.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, probs)
                plt.plot(fpr, tpr, label=f"{name}")
        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.images_dir / "roc_curve.png")
        plt.close()

    def load_metrics(self):
        if not self.metrics_path.exists():
            return {"models": [], "best_model": "Not available"}
        with open(self.metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_feature_importance(self):
        if not self.feature_importance_path.exists():
            return {"features": []}
        with open(self.feature_importance_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def predict(self, form_data: dict):
        if not self.model_path.exists():
            raise FileNotFoundError("Model file not found")
        with open(self.model_path, "rb") as handle:
            payload = pickle.load(handle)
        model = payload["model"]
        feature_columns = [
            "Current_Stock", "Minimum_Stock", "Maximum_Stock", "Average_Daily_Sales", "Lead_Time_Days",
            "Supplier_Rating", "Season", "Promotion", "Demand_Trend", "Inventory_Turnover",
            "Storage_Cost", "Expiry_Days", "Month"
        ]
        row = {col: 0 for col in feature_columns}
        for key, value in form_data.items():
            normalized_key = key.replace("_", " ")
            if key in row:
                row[key] = value
            else:
                for col in feature_columns:
                    if col.lower() == key.lower() or col.lower() == normalized_key.lower():
                        row[col] = value
                        break
        row["Current_Stock"] = float(row.get("Current_Stock", 0))
        row["Minimum_Stock"] = float(row.get("Minimum_Stock", 0))
        row["Maximum_Stock"] = float(row.get("Maximum_Stock", 0))
        row["Average_Daily_Sales"] = float(row.get("Average_Daily_Sales", 0))
        row["Lead_Time_Days"] = float(row.get("Lead_Time_Days", 0))
        row["Supplier_Rating"] = float(row.get("Supplier_Rating", 0))
        row["Inventory_Turnover"] = float(row.get("Inventory_Turnover", 0))
        row["Storage_Cost"] = float(row.get("Storage_Cost", 0))
        row["Expiry_Days"] = float(row.get("Expiry_Days", 0))
        row["Month"] = int(row.get("Month", 1))
        row["Season"] = row.get("Season", "Spring")
        row["Promotion"] = row.get("Promotion", "No")
        row["Demand_Trend"] = row.get("Demand_Trend", "Stable")
        row["Unit"] = row.get("Unit", "PCS")
        row["Breakdown_Hours"] = float(row.get("Breakdown_Hours", 0))
        row["Maintenance_Cost"] = float(row.get("Maintenance_Cost", 0))
        row["Reorder_Point"] = float(row.get("Reorder_Point", 0))
        row["Service_Level"] = float(row.get("Service_Level", 0))

        df = pd.DataFrame([row], columns=feature_columns)
        prediction = int(model.predict(df)[0])
        prob = float(model.predict_proba(df)[0][1])
        confidence = round(prob * 100, 1)
        if prediction == 1:
            recommendation = self._recommendation(form_data)
            priority = "High"
            order_qty = max(40, int((row["Maximum_Stock"] - row["Current_Stock"]) * 0.7))
            estimated_cost = round(order_qty * 120, 2)
            expected_profit = round(estimated_cost * 0.3, 2)
            risk_level = "High"
            reason = "Inventory is below the threshold and demand is elevated."
            label = "Yes"
        else:
            recommendation = self._recommendation(form_data)
            priority = "Low"
            order_qty = max(0, int((row["Maximum_Stock"] - row["Current_Stock"]) * 0.2))
            estimated_cost = round(order_qty * 120, 2)
            expected_profit = round(estimated_cost * 0.3, 2)
            risk_level = "Low"
            reason = "Stock level appears healthy for now."
            label = "No"

        return {
            "prediction": "Yes" if label == "Yes" else "No",
            "confidence": confidence,
            "reason": reason,
            "priority": priority,
            "suggested_quantity": order_qty,
            "estimated_cost": estimated_cost,
            "expected_profit": expected_profit,
            "risk_level": risk_level,
            "recommendation": recommendation,
        }

    def _recommendation(self, form_data: dict):
        current_stock = float(form_data.get("current_stock", 0))
        supplier_rating = float(form_data.get("supplier_rating", 0))
        average_daily_sales = float(form_data.get("average_daily_sales", 0))
        storage_cost = float(form_data.get("storage_cost", 0))
        expiry_days = float(form_data.get("expiry_days", 0))
        demand_trend = str(form_data.get("demand_trend", "Stable"))
        breakdown_hours = float(form_data.get("breakdown_hours", 0))
        maintenance_cost = float(form_data.get("maintenance_cost", 0))

        if current_stock < 50:
            return "Restock immediately and prioritize urgent replenishment."
        if supplier_rating < 3:
            return "Consider an alternate supplier because supplier reliability is low."
        if average_daily_sales > 20 and demand_trend == "Increasing":
            return "Demand is rising; increase reorder quantity to avoid stockouts."
        if storage_cost > 15:
            return "Storage costs are elevated; optimize inventory turnover and reduce excess stock."
        if breakdown_hours > 8 or maintenance_cost > 1000:
            return "Equipment reliability is a concern; schedule maintenance and review spare parts stocking."
        if expiry_days < 60:
            return "Expiry is near; run a discount or promotion to reduce aging inventory."
        return "Maintain regular replenishment and monitor demand trends."
