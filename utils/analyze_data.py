
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load historical weather dataset
df = pd.read_csv("data/historical_weather.csv")

# Convert date column into datetime format
df["date"] = pd.to_datetime(df["date"])

# Check duplicate records
duplicates = df.duplicated(subset=["date", "city"]).sum()

# Remove duplicate records if any
df = df.drop_duplicates(subset=["date", "city"])

# Sort dataset
df = df.sort_values(["city", "date"])

# Create output folder
os.makedirs("data/analysis", exist_ok=True)

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates found:", duplicates)

print("\n========== WEATHER SUMMARY ==========")
print(df.describe())

# Average weather conditions city-wise
city_summary = df.groupby("city").agg({
    "temperature_mean": "mean",
    "rainfall": "mean",
    "humidity": "mean",
    "wind_speed": "mean"
}).round(2)

print("\n========== CITY-WISE WEATHER SUMMARY ==========")
print(city_summary)

# Save summary
city_summary.to_csv("data/analysis/city_summary.csv")

# Graph 1: Average temperature by city
plt.figure(figsize=(10, 5))

city_summary["temperature_mean"].plot(
    kind="bar",
    title="Average Temperature by City"
)

plt.ylabel("Temperature (°C)")
plt.xlabel("City")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("data/analysis/average_temperature.png")
plt.close()

# Graph 2: Average rainfall by city
plt.figure(figsize=(10, 5))

city_summary["rainfall"].plot(
    kind="bar",
    title="Average Daily Rainfall by City"
)

plt.ylabel("Rainfall (mm)")
plt.xlabel("City")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("data/analysis/average_rainfall.png")
plt.close()

# Graph 3: Temperature trends over time
plt.figure(figsize=(12, 6))

for city in df["city"].unique():

    city_data = df[df["city"] == city]

    # 30-day rolling average smooths daily fluctuations
    rolling_temp = city_data.set_index("date")[
        "temperature_mean"
    ].rolling(window=30).mean()

    plt.plot(
        rolling_temp.index,
        rolling_temp.values,
        label=city
    )

plt.title("30-Day Average Temperature Trends (2020–2025)")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.tight_layout()
plt.savefig("data/analysis/temperature_trends.png")
plt.close()

print("\nAnalysis completed successfully!")
print("Graphs and summary saved inside data/analysis/")
