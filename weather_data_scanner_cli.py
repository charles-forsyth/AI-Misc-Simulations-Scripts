import pandas as pd
import numpy as np
import argparse
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Parse command line arguments
parser = argparse.ArgumentParser(description="Predict future temperatures based on historical weather data.")
parser.add_argument("csv_file", type=str, help="Path to the input CSV file containing historical weather data.")
parser.add_argument("prediction_date", type=str, help="Date to predict the temperature for (YYYY-MM-DD format).")
args = parser.parse_args()

# Load data from CSV
logging.info(f"Loading data from {args.csv_file}")
df = pd.read_csv(args.csv_file, sep=",", header=0, engine="python")

# Debug: Print first few rows to confirm correct loading
logging.info("First few rows of dataset:")
logging.info(df.head())

# Convert numeric columns
numeric_cols = ["tmin", "tavg", "tmax", "prcp", "wspd", "pres"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert Date to datetime
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")

# Feature engineering: add 'DayOfYear' to capture seasonal patterns
df["DayOfYear"] = df["date"].dt.dayofyear

# Sort by Date
df.sort_values(by="date", inplace=True)

# Create target: shift avg temp by -1 day (predict next day's temp)
df["TargetAvgTemp"] = df["tavg"].shift(-1)

# Impute missing values instead of dropping
for col in ["tmin", "tmax", "prcp", "wspd", "pres", "TargetAvgTemp"]:
    df[col].fillna(df[col].median(), inplace=True)
logging.info(f"Dataset shape after preprocessing: {df.shape}")

# Select features and target
features = ["tmin", "tmax", "prcp", "wspd", "pres", "DayOfYear"]
X = df[features]
y = df["TargetAvgTemp"]

# Train/test split
train_size = int(0.8 * len(df))
if train_size == 0 or len(df) < 2:
    logging.error("Not enough data to split into training and testing sets!")
    raise ValueError("Not enough data to split into training and testing sets!")

X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# Train RandomForestRegressor
if len(X_train) > 0:
    logging.info("Training RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate using RMSE
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5  # Manual square root for older versions
    logging.info(f"Test RMSE: {rmse}")

    # Function to predict any future date
    def predict_future_date(target_date):
        """Predicts the temperature for a given future date."""
        target_date = pd.to_datetime(target_date, format="%Y-%m-%d")
        day_of_year = target_date.timetuple().tm_yday
        
        # Use the last available row's weather stats as a base for future prediction
        day_of_year_series = df.groupby('DayOfYear').mean()
        last_known_data = day_of_year_series.loc[day_of_year, ["tmin", "tmax", "prcp", "wspd", "pres"]].values.reshape(1, -1)
        future_features = pd.DataFrame([np.append(last_known_data, day_of_year)], columns=features)
        
        prediction = model.predict(future_features)[0]
        fahrenheit = (prediction * 9/5) + 32
        logging.info(f"Predicted Avg Temp for {target_date.date()}: {fahrenheit:.2f} °F ({prediction:.2f} °C)")
        return prediction
    
    # Predict the given date from command line argument
    predict_future_date(args.prediction_date)
else:
    logging.warning("Not enough data to train the model.")

def display_menu():
    """Display the main menu options."""
    print("\nWeather Data Analysis Menu:")
    print("1. Basic Statistics")
    print("2. Temperature Forecast")
    print("3. Temperature Trends")
    print("4. Correlation Analysis")
    print("5. Monthly Averages")
    print("0. Exit")
    return input("Select an option (0-5): ")

def basic_statistics(df):
    """Display basic statistical measures for numerical columns."""
    print("\nBasic Statistics:")
    stats = df[numeric_cols].describe()
    print(stats)
    
def analyze_temperature_trends(df):
    """Analyze and display temperature trends."""
    print("\nTemperature Trends:")
    yearly_avg = df.groupby(df['date'].dt.year)['tavg'].mean()
    print("\nYearly Average Temperatures:")
    print(yearly_avg)
    
    # Calculate and display temperature extremes
    print("\nTemperature Extremes:")
    print(f"Highest recorded temperature: {df['tmax'].max():.2f}°C")
    print(f"Lowest recorded temperature: {df['tmin'].min():.2f}°C")

def correlation_analysis(df):
    """Display correlation matrix for weather variables."""
    print("\nCorrelation Analysis:")
    corr_matrix = df[numeric_cols].corr()
    print(corr_matrix)

def monthly_averages(df):
    """Calculate and display monthly averages for all metrics."""
    print("\nMonthly Averages:")
    monthly_stats = df.groupby(df['date'].dt.month)[numeric_cols].mean()
    monthly_stats.index = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    print(monthly_stats)

# Modified main execution flow
if __name__ == "__main__":
    while True:
        choice = display_menu()
        
        if choice == '0':
            print("Exiting program...")
            break
        elif choice == '1':
            basic_statistics(df)
        elif choice == '2':
            date_input = input("Enter prediction date (YYYY-MM-DD): ")
            try:
                predict_future_date(date_input)
            except Exception as e:
                logging.error(f"Error making prediction: {e}")
        elif choice == '3':
            analyze_temperature_trends(df)
        elif choice == '4':
            correlation_analysis(df)
        elif choice == '5':
            monthly_averages(df)
        else:
            print("Invalid option. Please try again.")
        
        input("\nPress Enter to continue...")

