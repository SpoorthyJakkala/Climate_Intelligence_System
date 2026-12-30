
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Climate Intelligence System",
    page_icon="🌍",
    layout="wide"
)

# ==================================================
# 2. THEME
# ==================================================

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [
    "#087E8B",
    "#12304A",
    "#2A9D8F",
    "#E9C46A",
    "#F4A261"
]
px.defaults.color_continuous_scale = "Teal"

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DCE5EF;
}

div[data-testid="stMetric"] label {
    color: #12304A;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #087E8B;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "historical_weather.csv"

TEMP_MODEL_PATH = (
    BASE_DIR / "models" / "best_temperature_model.pkl"
)

RAIN_MODEL_PATH = (
    BASE_DIR / "models" / "best_rainfall_model.pkl"
)

# ==================================================
# 4. LOAD DATA AND MODELS
# ==================================================

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values(
        ["city", "date"]
    ).reset_index(drop=True)

    return data


@st.cache_resource
def load_models():

    temperature_model = joblib.load(TEMP_MODEL_PATH)

    rainfall_model = joblib.load(RAIN_MODEL_PATH)

    return temperature_model, rainfall_model


try:

    df = load_data()

    temp_model, rain_model = load_models()

except Exception as error:

    st.error(f"Error loading project files: {error}")

    st.stop()


# ==================================================
# 5. FEATURE ENGINEERING
# MUST MATCH train_model.py EXACTLY
# ==================================================

FEATURE_COLUMNS = [
    "city",
    "month",
    "day_of_year",
    "day_sin",
    "day_cos",
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "rainfall",
    "humidity",
    "wind_speed",
    "temperature_mean_lag_1",
    "temperature_mean_lag_2",
    "temperature_mean_lag_3",
    "temperature_mean_lag_7",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_7",
    "temperature_rolling_7",
    "rainfall_rolling_7"
]


def create_prediction_features(data):

    data = data.sort_values(
        ["city", "date"]
    ).copy()

    for column in ["temperature_mean", "rainfall"]:

        for lag in [1, 2, 3, 7]:

            data[f"{column}_lag_{lag}"] = (
                data.groupby("city")[column].shift(lag)
            )

    # Same rolling calculation as train_model.py
    data["temperature_rolling_7"] = (
        data.groupby("city")["temperature_mean"]
        .transform(lambda x: x.rolling(7).mean())
    )

    data["rainfall_rolling_7"] = (
        data.groupby("city")["rainfall"]
        .transform(lambda x: x.rolling(7).mean())
    )

    data["month"] = data["date"].dt.month

    data["day_of_year"] = data["date"].dt.day_of_year

    data["day_sin"] = np.sin(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    data["day_cos"] = np.cos(
        2 * np.pi * data["day_of_year"] / 365.25
    )

    return data


# ==================================================
# 6. MAIN TITLE
# ==================================================

st.markdown(
    '<div style="background-color:#FFFFFF; padding:28px; '
    'border-radius:16px; margin-bottom:25px; '
    'border:1px solid #DCE5EF;">'
    '<div style="color:#000000; font-size:32px; '
    'font-weight:800;">🌍 Climate Intelligence</div>'
    '<div style="color:#444444; font-size:16px; margin-top:10px;">'
    'AI-powered Weather Prediction & Climate Analysis'
    '</div></div>',
    unsafe_allow_html=True
)

# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🌍 Climate Intelligence")

st.sidebar.markdown("---")

section = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Overview",
        "Historical Analysis",
        "Next-Day Prediction",
        "Anomaly Detection",
        "Risk Assessment",
        "Recommendations"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI-Based Climate Monitoring System"
)


# ==================================================
# 8. OVERVIEW
# ==================================================

if section == "Overview":

    st.header("📊 Climate Overview")

    st.write(
        "Explore historical weather information "
        "and machine-learning insights."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Cities",
        df["city"].nunique()
    )

    col3.metric(
        "Average Temperature",
        f"{df['temperature_mean'].mean():.2f} °C"
    )

    col4.metric(
        "Average Rainfall",
        f"{df['rainfall'].mean():.2f} mm"
    )

    st.subheader("Weather Dataset")

    st.dataframe(
        df.head(20),
        width="stretch"
    )

    st.subheader("City-wise Average Temperature")

    city_temp = (
        df.groupby("city")["temperature_mean"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        city_temp,
        x="city",
        y="temperature_mean",
        title="Average Temperature by City",
        labels={
            "city": "City",
            "temperature_mean": "Temperature (°C)"
        }
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ==================================================
# 9. HISTORICAL ANALYSIS
# ==================================================

elif section == "Historical Analysis":

    st.header("📈 Historical Weather Analysis")

    selected_city = st.selectbox(
        "Select City",
        sorted(df["city"].unique())
    )

    city_data = (
        df[df["city"] == selected_city]
        .sort_values("date")
        .copy()
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Temperature Trend")

        fig = px.line(
            city_data,
            x="date",
            y="temperature_mean",
            title=f"{selected_city} Temperature Trend",
            labels={
                "date": "Date",
                "temperature_mean": "Temperature (°C)"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with col2:

        st.subheader("Rainfall Trend")

        fig = px.line(
            city_data,
            x="date",
            y="rainfall",
            title=f"{selected_city} Rainfall Trend",
            labels={
                "date": "Date",
                "rainfall": "Rainfall (mm)"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.subheader("Monthly Weather Analysis")

    city_data["month"] = city_data["date"].dt.month

    monthly = (
        city_data.groupby("month")
        .agg(
            Average_Temperature=("temperature_mean", "mean"),
            Average_Rainfall=("rainfall", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        monthly,
        width="stretch"
    )


# ==================================================
# 10. NEXT-DAY PREDICTION
# ==================================================

elif section == "Next-Day Prediction":

    st.header("🔮 Next-Day Weather Prediction")

    st.write(
        "Predict the next day's temperature and rainfall "
        "using the trained machine-learning models."
    )

    selected_city = st.selectbox(
        "Choose City",
        sorted(df["city"].unique())
    )

    city_data = (
        df[df["city"] == selected_city]
        .sort_values("date")
        .copy()
    )

    # Generate all 21 training features
    featured_data = create_prediction_features(city_data)

    # Select latest record with complete features
    valid_data = featured_data.dropna(
        subset=FEATURE_COLUMNS
    )

    if valid_data.empty:

        st.warning(
            "Not enough historical records to generate a prediction."
        )

    else:

        latest = valid_data.iloc[[-1]]

        # IMPORTANT: Send all 21 features in the
        # exact order used during model training.
        X_latest = latest[FEATURE_COLUMNS].copy()

        try:

            predicted_temp = float(
                temp_model.predict(X_latest)[0]
            )

            predicted_rain = float(
                rain_model.predict(X_latest)[0]
            )

            predicted_rain = max(0, predicted_rain)

            last_date = pd.to_datetime(
                latest["date"].iloc[0]
            )

            next_date = last_date + pd.Timedelta(days=1)

            st.success(
                f"Prediction generated for "
                f"{selected_city} - "
                f"{next_date.strftime('%d %B %Y')}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Temperature",
                f"{predicted_temp:.2f} °C"
            )

            col2.metric(
                "Predicted Rainfall",
                f"{predicted_rain:.2f} mm"
            )

            st.subheader("Prediction Summary")

            prediction_summary = pd.DataFrame({
                "Parameter": [
                    "Temperature",
                    "Rainfall"
                ],
                "Predicted Value": [
                    round(predicted_temp, 2),
                    round(predicted_rain, 2)
                ],
                "Unit": [
                    "°C",
                    "mm"
                ]
            })

            st.dataframe(
                prediction_summary,
                width="stretch"
            )

            # Compare with actual next-day historical
            # value when that record exists in the dataset.
            actual_next_day = city_data[
                city_data["date"] == next_date
            ]

            if not actual_next_day.empty:

                actual_temp = float(
                    actual_next_day["temperature_mean"].iloc[0]
                )

                actual_rain = float(
                    actual_next_day["rainfall"].iloc[0]
                )

                st.subheader(
                    "Predicted vs Actual Comparison"
                )

                comparison = pd.DataFrame({
                    "Parameter": [
                        "Temperature",
                        "Rainfall"
                    ],
                    "Predicted": [
                        predicted_temp,
                        predicted_rain
                    ],
                    "Actual": [
                        actual_temp,
                        actual_rain
                    ]
                })

                st.dataframe(
                    comparison.round(2),
                    width="stretch"
                )

                temp_comparison = pd.DataFrame({
                    "Type": ["Predicted", "Actual"],
                    "Value": [predicted_temp, actual_temp]
                })

                fig1 = px.bar(
                    temp_comparison,
                    x="Type",
                    y="Value",
                    title="Temperature: Predicted vs Actual",
                    labels={
                        "Value": "Temperature (°C)"
                    }
                )

                st.plotly_chart(
                    fig1,
                    width="stretch"
                )

                rain_comparison = pd.DataFrame({
                    "Type": ["Predicted", "Actual"],
                    "Value": [predicted_rain, actual_rain]
                })

                fig2 = px.bar(
                    rain_comparison,
                    x="Type",
                    y="Value",
                    title="Rainfall: Predicted vs Actual",
                    labels={
                        "Value": "Rainfall (mm)"
                    }
                )

                st.plotly_chart(
                    fig2,
                    width="stretch"
                )

                st.caption(
                    "Actual values are shown only when the "
                    "next day's historical record is available. "
                    "This is a historical comparison, not a live forecast."
                )

            else:

                st.info(
                    "No actual next-day record is available "
                    "for comparison. The model prediction is displayed above."
                )

            st.subheader("Recent Temperature History")

            recent = city_data.tail(14)

            fig3 = px.line(
                recent,
                x="date",
                y="temperature_mean",
                markers=True,
                title="Recent Temperature History"
            )

            st.plotly_chart(
                fig3,
                width="stretch"
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )


# ==================================================
# 11. ANOMALY DETECTION
# ==================================================

elif section == "Anomaly Detection":

    st.header("🚨 Weather Anomaly Detection")

    st.write(
        "Identify unusual temperature and rainfall "
        "values using statistical analysis."
    )

    selected_city = st.selectbox(
        "Select City",
        sorted(df["city"].unique())
    )

    city_data = df[
        df["city"] == selected_city
    ].copy()

    temperature_mean = city_data[
        "temperature_mean"
    ].mean()

    temperature_std = city_data[
        "temperature_mean"
    ].std()

    rainfall_mean = city_data[
        "rainfall"
    ].mean()

    rainfall_std = city_data[
        "rainfall"
    ].std()

    if (
        temperature_std == 0
        or rainfall_std == 0
        or pd.isna(temperature_std)
        or pd.isna(rainfall_std)
    ):

        st.warning(
            "Insufficient variation for anomaly detection."
        )

    else:

        city_data["Temperature_Z"] = (
            city_data["temperature_mean"] - temperature_mean
        ) / temperature_std

        city_data["Rainfall_Z"] = (
            city_data["rainfall"] - rainfall_mean
        ) / rainfall_std

        anomalies = city_data[
            (
                city_data["Temperature_Z"].abs() > 2
            )
            |
            (
                city_data["Rainfall_Z"].abs() > 2
            )
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Records",
            len(city_data)
        )

        col2.metric(
            "Detected Anomalies",
            len(anomalies)
        )

        st.subheader("Detected Anomaly Records")

        st.dataframe(
            anomalies[
                [
                    "date",
                    "temperature_mean",
                    "rainfall",
                    "Temperature_Z",
                    "Rainfall_Z"
                ]
            ],
            width="stretch"
        )

        city_data["Status"] = np.where(
            city_data["Temperature_Z"].abs() > 2,
            "Temperature Anomaly",
            "Normal"
        )

        fig = px.scatter(
            city_data,
            x="date",
            y="temperature_mean",
            color="Status",
            title="Temperature Anomaly Detection",
            labels={
                "date": "Date",
                "temperature_mean": "Temperature (°C)"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


# ==================================================
# 12. RISK ASSESSMENT
# ==================================================

elif section == "Risk Assessment":

    st.header("⚠️ Weather Risk Assessment")

    st.write(
        "Classify weather conditions using "
        "illustrative temperature and rainfall thresholds."
    )

    selected_city = st.selectbox(
        "Choose City",
        sorted(df["city"].unique())
    )

    city_data = (
        df[df["city"] == selected_city]
        .sort_values("date")
    )

    latest = city_data.iloc[-1]

    temperature = float(
        latest["temperature_mean"]
    )

    rainfall = float(
        latest["rainfall"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Latest Temperature",
        f"{temperature:.2f} °C"
    )

    col2.metric(
        "Latest Rainfall",
        f"{rainfall:.2f} mm"
    )

    if temperature >= 40 or rainfall >= 100:

        risk = "High Risk"

        message = (
            "Unusually high temperature or rainfall value."
        )

    elif temperature >= 35 or rainfall >= 50:

        risk = "Moderate Risk"

        message = (
            "Weather conditions may require attention."
        )

    else:

        risk = "Low Risk"

        message = (
            "No high-risk demonstration threshold was reached."
        )

    st.subheader("Risk Classification")

    if risk == "High Risk":

        st.error(f"🔴 {risk}")

    elif risk == "Moderate Risk":

        st.warning(f"🟠 {risk}")

    else:

        st.success(f"🟢 {risk}")

    st.write(message)

    st.caption(
        "These are illustrative project thresholds, "
        "not official meteorological warnings."
    )


# ==================================================
# 13. RECOMMENDATIONS
# ==================================================

elif section == "Recommendations":

    st.header("🌱 Climate Action Recommendations")

    selected_city = st.selectbox(
        "Select City",
        sorted(df["city"].unique())
    )

    city_data = (
        df[df["city"] == selected_city]
        .sort_values("date")
    )

    latest = city_data.iloc[-1]

    temperature = float(
        latest["temperature_mean"]
    )

    rainfall = float(
        latest["rainfall"]
    )

    st.subheader("Latest Weather Conditions")

    col1, col2 = st.columns(2)

    col1.metric(
        "Temperature",
        f"{temperature:.2f} °C"
    )

    col2.metric(
        "Rainfall",
        f"{rainfall:.2f} mm"
    )

    st.subheader("Suggested Actions")

    if temperature >= 35:

        st.warning("High temperature condition")

        st.write("""
        - Increase tree plantation and green cover.
        - Encourage water conservation.
        - Reduce unnecessary outdoor exposure during hot periods.
        - Promote energy-efficient cooling systems.
        """)

    else:

        st.success(
            "Temperature is below the demonstration heat threshold."
        )

        st.write("""
        - Continue planting and protecting trees.
        - Encourage renewable energy usage.
        - Monitor temperature changes regularly.
        """)

    if rainfall >= 50:

        st.warning("High rainfall condition")

        st.write("""
        - Keep drainage systems clean.
        - Monitor areas vulnerable to waterlogging.
        - Encourage rainwater harvesting.
        - Follow official weather alerts.
        """)

    else:

        st.info(
            "Rainfall is below the demonstration high-rainfall threshold."
        )

        st.write("""
        - Store rainwater whenever possible.
        - Use water efficiently.
        - Promote sustainable water management.
        """)

    st.subheader("Long-Term Climate Action")

    st.write("""
    1. Increase green spaces.
    2. Promote renewable energy.
    3. Reduce air pollution.
    4. Improve water conservation.
    5. Encourage sustainable transportation.
    6. Monitor changing weather patterns.
    """)


# ==================================================
# 14. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#52606D; padding:15px;">
        <b>Climate Intelligence & Weather Prediction System</b>
        <br>
        Developed using Python, Machine Learning and Streamlit
        <br>
        <small>Academic Project | AI & Machine Learning</small>
    </div>
    """,
    unsafe_allow_html=True
)
