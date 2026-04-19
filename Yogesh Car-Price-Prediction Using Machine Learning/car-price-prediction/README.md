# 🚗 CarCast — Car Resale Price Prediction System

A production-ready machine learning web application that predicts used car resale prices using **Random Forest Regression** with a **96.5% R² accuracy score**.

---

## 📸 Overview

CarCast helps buyers and sellers make data-driven decisions by estimating the fair market resale value of a used car based on key vehicle attributes.

---

## 🧰 Technologies Used

| Layer        | Stack                                |
|-------------|--------------------------------------|
| ML/Data      | Python, Scikit-learn, Pandas, NumPy  |
| Visualisation| Matplotlib, Seaborn                  |
| Backend      | Flask (Python)                       |
| Frontend     | HTML5, CSS3 (custom), Vanilla JS     |
| Deployment   | Render / Railway / Gunicorn          |

---

## 🎯 Features

- **AI Prediction** — Random Forest model with 96.5% R²
- **Price Range** — Returns ±8% confidence range
- **Dynamic UI** — Pill selectors, animated slider, live result panel
- **EDA Charts** — 4 embedded analysis charts (price distribution, year trend, mileage scatter, feature importance)
- **Model Comparison** — Linear Regression vs Random Forest metrics displayed
- **Responsive Design** — Works on desktop and mobile

---

## 📁 Project Structure

```
car-price-prediction/
├── data/
│   └── car_data.csv            # Synthetic training dataset (2,000 records)
├── models/
│   ├── car_price_model.pkl     # Trained Random Forest model
│   ├── encoders.pkl            # Label encoders for categorical features
│   └── model_meta.json         # Model metadata, options, metrics
├── static/
│   └── images/                 # EDA chart PNGs
├── templates/
│   └── index.html              # Main UI (Jinja2 template)
├── app.py                      # Flask application
├── train_model.py              # Training pipeline
├── generate_data.py            # Dataset generator
├── requirements.txt
└── README.md
```

---

## 🚀 Running Locally

### Prerequisites
- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/your-username/car-price-prediction.git
cd car-price-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset (if not already present)
python generate_data.py

# 4. Train the model (generates charts + saves .pkl files)
python train_model.py

# 5. Start the Flask app
python app.py
```

Open your browser at **http://localhost:5000**

---

## 🤖 Model Details

### Features Used
| Feature           | Type        | Description                       |
|-------------------|-------------|-----------------------------------|
| Brand             | Categorical | Car manufacturer                  |
| Model             | Categorical | Car model name                    |
| Year              | Numerical   | Manufacturing year                |
| Car_Age           | Engineered  | `2024 - Year`                     |
| Mileage           | Numerical   | Odometer reading                  |
| Mileage_Per_Year  | Engineered  | `Mileage / Car_Age`               |
| Fuel_Type         | Categorical | Petrol / Diesel / Electric / Hybrid|
| Transmission      | Categorical | Manual / Automatic                |
| Location          | Categorical | City where car is listed          |
| Is_Luxury         | Engineered  | 1 if BMW or Mercedes              |

### Results

| Model             | R² Score | RMSE     |
|-------------------|----------|----------|
| Linear Regression | ~92.7%   | ~$3,266  |
| **Random Forest** | **96.5%**| **$2,254**|

---

## ☁️ Deployment

### Deploy on Render

1. Push your code to GitHub
2. Create a new **Web Service** on [render.com](https://render.com)
3. Set:
   - **Build Command**: `pip install -r requirements.txt && python generate_data.py && python train_model.py`
   - **Start Command**: `gunicorn app:app`
4. Done! Render will auto-deploy on every push.

### Deploy on Railway

1. Install Railway CLI: `npm i -g @railway/cli`
2. `railway login && railway init && railway up`
3. Set environment: `railway variables set PORT=8080`

### Add a Procfile (for both platforms)
```
web: gunicorn app:app --bind 0.0.0.0:$PORT
```

---

## 📊 API Endpoints

| Method | Route            | Description                  |
|--------|------------------|------------------------------|
| GET    | `/`              | Main prediction UI           |
| POST   | `/predict`       | JSON prediction endpoint     |
| GET    | `/models_info`   | Model metrics JSON           |
| GET    | `/get_models/<brand>` | Models for a brand      |

### POST /predict — Request Body
```json
{
  "brand": "Toyota",
  "model_name": "Camry",
  "year": "2019",
  "mileage": "45000",
  "fuel_type": "Petrol",
  "transmission": "Automatic",
  "location": "New York"
}
```

### POST /predict — Response
```json
{
  "success": true,
  "price": 18400,
  "price_low": 16928,
  "price_high": 19872,
  "car_age": 5
}
```

---

## 👤 Author

Built with ❤️ using Python, Flask, and Scikit-learn.
