from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os

app = Flask(__name__)

# Global model and data
model = None
data = None
metrics = {}
genre_sales = {}
platform_sales = {}
correlation_data = {}

def train_model():
    global model, data, metrics, genre_sales, platform_sales, correlation_data

    csv_path = os.path.join(os.path.dirname(__file__), "vgsales.csv")
    if not os.path.exists(csv_path):
        return False, "vgsales.csv not found. Please place it in the project root."

    data = pd.read_csv(csv_path)
    data = data.dropna()

    # Genre sales
    genre_sales = (
        data.groupby("Genre")["Global_Sales"].sum().sort_values(ascending=False).to_dict()
    )

    # Platform sales (top 15)
    platform_sales = (
        data.groupby("Platform")["Global_Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .to_dict()
    )

    # Correlation matrix (numeric only)
    numeric_cols = ["Rank", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
    corr = data[numeric_cols].corr().round(3)
    correlation_data = corr.to_dict()

    # Model training
    X = data[["Rank", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]]
    y = data["Global_Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "total_records": int(len(data)),
    }

    return True, "Model trained successfully."


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({"trained": model is not None})


@app.route("/api/train", methods=["POST"])
def train():
    success, message = train_model()
    if success:
        return jsonify({"success": True, "message": message, "metrics": metrics})
    return jsonify({"success": False, "message": message}), 400


@app.route("/api/dashboard")
def dashboard():
    if model is None:
        return jsonify({"error": "Model not trained yet"}), 400
    return jsonify({
        "metrics": metrics,
        "genre_sales": genre_sales,
        "platform_sales": platform_sales,
        "correlation": correlation_data,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not trained yet"}), 400

    body = request.get_json()
    try:
        features = pd.DataFrame([{
            "Rank": float(body["rank"]),
            "NA_Sales": float(body["na_sales"]),
            "EU_Sales": float(body["eu_sales"]),
            "JP_Sales": float(body["jp_sales"]),
            "Other_Sales": float(body["other_sales"]),
        }])
        prediction = model.predict(features)[0]
        return jsonify({"prediction": round(float(prediction), 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
