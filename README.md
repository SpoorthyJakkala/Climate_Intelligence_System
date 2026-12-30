
# 🌍 Climate Intelligence & Weather Prediction System

A Machine Learning-based weather prediction and climate analysis system built using Python. This project analyses historical weather data, predicts next-day weather conditions, detects unusual weather patterns and provides climate-related recommendations through an interactive Streamlit dashboard.

## 📌 Project Overview

The Climate Intelligence System uses historical weather data from five major Indian cities to analyse temperature and rainfall patterns and predict next-day weather conditions.

The application combines data analysis, machine learning and interactive visualizations to make weather information easier to understand.

## ✨ Key Features

- **Weather Overview:** Displays important weather statistics and city-wise comparisons.
- **Historical Analysis:** Analyses temperature and rainfall trends.
- **Next-Day Prediction:** Predicts next-day temperature and rainfall.
- **Anomaly Detection:** Identifies unusual weather patterns.
- **Risk Assessment:** Classifies weather conditions based on risk.
- **Climate Recommendations:** Provides suggestions based on weather conditions.

## 📊 Dataset

The project uses historical weather data collected through the Open-Meteo Historical Weather API.

**Cities covered:**
- Hyderabad
- Delhi
- Mumbai
- Chennai
- Bengaluru

**Dataset details:**
- Total records: 10,880
- Period: January 2020 – December 2025
- Weather attributes: Temperature, rainfall, humidity and wind speed.

## 🤖 Machine Learning Models

Five machine learning algorithms were compared:

1. Random Forest
2. Extra Trees
3. Gradient Boosting
4. HistGradientBoosting
5. XGBoost

### Model Performance

**Temperature Prediction (HistGradientBoosting)**

- MAE: 0.603 °C
- RMSE: 0.818 °C
- R² Score: 0.955

**Rainfall Prediction (HistGradientBoosting)**

- MAE: 3.322 mm
- RMSE: 8.386 mm
- R² Score: 0.365

The models were selected based on Mean Absolute Error (MAE). Rainfall prediction has more limited accuracy than temperature prediction.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| XGBoost | Model comparison |
| Plotly | Interactive visualizations |
| Streamlit | Dashboard development |
| Matplotlib | Data visualization |

## 📁 Project Structure

```text
Climate-Intelligence-System/
│
├── data/
│   ├── historical_weather.csv
│   └── analysis/
│       ├── city_summary.csv
│       ├── average_temperature.png
│       ├── average_rainfall.png
│       ├── temperature_trends.png
│       └── model_comparison.csv
│
├── models/
│   ├── best_temperature_model.pkl
│   ├── best_rainfall_model.pkl
│   ├── model_features.pkl
│   ├── rainfall_model.pkl
│   └── temperature_model.pkl
│
├── utils/
│   ├── download_data.py
│   └── analyze_data.py
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/SpoorthyJakkala/Climate_Intelligence_System.git
```

**2. Navigate to the project folder**

```bash
cd Climate_Intelligence_System
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the virtual environment (Windows)**

```powershell
.\venv\Scripts\Activate.ps1
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
python -m streamlit run app.py
```

## 🎯 Project Objective

The main objective of this project is to explore how machine learning and data analytics can be applied to weather prediction and climate awareness.

It provides practical experience in data collection, preprocessing, model training, evaluation and interactive dashboard development.

⭐ If you find this project interesting, feel free to explore the repository!

## 👩‍💻 Developed By

**Spoorthy Jakkala**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: [SpoorthyJakkala](https://github.com/SpoorthyJakkala)

---
## 📄 Project Documentation & Screenshots

Explore the complete project documentation, including dashboard screenshots, visualizations, predictions, anomaly detection, risk assessment and recommendations.

[📥 View Climate Intelligence System (PDF)](Climate_Intelligence_System.pdf)

