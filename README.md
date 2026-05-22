# 🎮 Video Game Sales Predictor

A machine learning web application that predicts **global video game sales** using a Decision Tree Regressor. Built with Flask, scikit-learn, and Chart.js.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0-green?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=flat-square)

---

## 📌 Features

- **Interactive dashboard** — visualize sales by genre and platform
- **Correlation matrix** — explore feature relationships
- **Live prediction** — enter regional sales data and get a global sales estimate
- **Model metrics** — R², MAE, and RMSE displayed after training

---

## 🗂️ Project Structure

```
vgsales-predictor/
├── app.py                  # Flask backend + ML logic
├── requirements.txt        # Python dependencies
├── vgsales.csv             # Dataset (add manually — not tracked by git)
├── templates/
│   └── index.html          # Frontend dashboard
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/vgsales-predictor.git
cd vgsales-predictor
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the dataset
Download `vgsales.csv` from [Kaggle — Video Game Sales](https://www.kaggle.com/datasets/gregorut/videogamesales) and place it in the project root.

### 5. Run the app
```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 🧠 How It Works

| Step | Description |
|------|-------------|
| **Data Loading** | Reads `vgsales.csv` using pandas |
| **Preprocessing** | Drops rows with missing values |
| **Feature Engineering** | Uses `Rank`, `NA_Sales`, `EU_Sales`, `JP_Sales`, `Other_Sales` |
| **Model** | `DecisionTreeRegressor` from scikit-learn |
| **Split** | 80% train / 20% test (`random_state=42`) |
| **Evaluation** | R², MAE, RMSE on test set |

---

## 📊 Dataset

- **Source:** [Kaggle — Video Game Sales with Ratings](https://www.kaggle.com/datasets/gregorut/videogamesales)
- **Records:** ~16,500 games
- **Features:** Rank, Name, Platform, Year, Genre, Publisher, NA/EU/JP/Other/Global Sales

---

## 📈 Model Performance

Metrics are computed on the held-out test set (20%) after training. Results vary slightly due to the nature of decision trees, but typically achieve:

- **R²:** ~0.99 (regional sales are near-perfectly predictive of global sales)
- **MAE:** < 0.01M units

> High R² is expected because Global_Sales is the sum of regional sales — the model effectively learns this arithmetic relationship.

---

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **ML:** scikit-learn, pandas, NumPy
- **Frontend:** Vanilla JS, Chart.js, Google Fonts

---

## 📄 License

MIT License — free to use and modify.
