
import requests
import pandas as pd
import os
import time

# Open-Meteo historical weather API
API_URL = "https://archive-api.open-meteo.com/v1/archive"

# Indian cities and their geographical coordinates
CITIES = {
    "Hyderabad": {"latitude": 17.3850, "longitude": 78.4867},
    "Delhi": {"latitude": 28.6139, "longitude": 77.2090},
    "Mumbai": {"latitude": 19.0760, "longitude": 72.8777},
    "Chennai": {"latitude": 13.0827, "longitude": 80.2707},
    "Bengaluru": {"latitude": 12.9716, "longitude": 77.5946}
}

# Weather information to collect
WEATHER_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max"
]

def download_city_weather(city, coordinates):

    print(f"\nDownloading weather data for {city}...")

    parameters = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "start_date": "2020-01-01",
        "end_date": "2025-12-15",
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "Asia/Kolkata"
    }

    try:
        response = requests.get(
            API_URL,
            params=parameters,
            timeout=60
        )

        response.raise_for_status()

        weather_data = response.json()

        if "daily" not in weather_data:
            raise ValueError("Daily weather data was not returned.")

        df = pd.DataFrame(weather_data["daily"])

        df = df.rename(columns={
    "time": "date",
    "temperature_2m_mean": "temperature_mean",
    "temperature_2m_max": "temperature_max",
    "temperature_2m_min": "temperature_min",
    "precipitation_sum": "rainfall",
    "relative_humidity_2m_mean": "humidity",
    "wind_speed_10m_max": "wind_speed"
})

        df["city"] = city

        print(f"Successfully downloaded {len(df)} records for {city}.")

        return df

    except requests.exceptions.RequestException as error:
        print(f"Network/API error for {city}: {error}")

    except (ValueError, KeyError) as error:
        print(f"Data processing error for {city}: {error}")

    return None


def main():

    all_city_data = []

    for city, coordinates in CITIES.items():

        city_df = download_city_weather(city, coordinates)

        if city_df is not None:
            all_city_data.append(city_df)

        time.sleep(1)

    if not all_city_data:
        print("\nNo weather data was downloaded.")
        return

    final_df = pd.concat(all_city_data, ignore_index=True)

    # Create the data folder if it does not exist
    os.makedirs("data", exist_ok=True)

    # Save the combined dataset
    output_path = os.path.join("data", "historical_weather.csv")

    final_df.to_csv(output_path, index=False)

    print("\n===================================")
    print("WEATHER DATA COLLECTION COMPLETED")
    print("===================================")

    print(f"Total records: {len(final_df)}")
    print(f"Cities collected: {final_df['city'].nunique()}")
    print(f"Saved file: {output_path}")

    print("\nDataset preview:")
    print(final_df.head())

    print("\nMissing values:")
    print(final_df.isnull().sum())


if __name__ == "__main__":
    main()
