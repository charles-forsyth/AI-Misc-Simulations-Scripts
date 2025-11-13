import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta

# 1. Load data (CSV must be comma-separated)
file_path = "weather.csv"
df = pd.read_csv(file_path, sep=",", header=0, engine="python")

# Debug: Print first few rows to confirm correct loading
print("First few rows of dataset:")
print(df.head())

# 2. Convert numeric columns
numeric_cols = ["tmin", "tavg", "tmax", "prcp", "wspd", "pres"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 3. Convert Date to datetime
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")

# 4. Feature engineering: add 'DayOfYear' to capture seasonal patterns
df["DayOfYear"] = df["date"].dt.dayofyear

# Sort by Date
df.sort_values(by="date", inplace=True)

# 5. Create target: shift avg temp by -1 day (predict next day's temp)
df["TargetAvgTemp"] = df["tavg"].shift(-1)

# Drop rows with missing values
df.dropna(subset=["tmin", "tmax", "prcp", "wspd", "pres", "TargetAvgTemp"], inplace=True)

# Debug: Check dataset size
print(f"Dataset shape after preprocessing: {df.shape}")

# 6. Select features and target
features = ["tmin", "tmax", "prcp", "wspd", "pres", "DayOfYear"]
X = df[features]
y = df["TargetAvgTemp"]

# Debug: Check feature matrix and target variable
print(f"Features shape: {X.shape}, Target shape: {y.shape}")
print(f"Missing values in X: \n{X.isna().sum()}")

# 7. Train/test split
train_size = int(0.8 * len(df))
if train_size == 0 or len(df) < 2:
    raise ValueError("Not enough data to split into training and testing sets!")

X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# 8. Train RandomForestRegressor
if len(X_train) > 0:
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 9. Evaluate using RMSE
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5  # Manual square root for older versions
    print("Test RMSE:", rmse)

    # 10. Function to predict any future date
    def predict_future_date(target_date):
        """Predicts the temperature for a given future date."""
        target_date = pd.to_datetime(target_date, format="%Y-%m-%d")
        day_of_year = target_date.timetuple().tm_yday
        
        # Use the last available row's weather stats as a base for future prediction
        last_known_data = df.iloc[-1][["tmin", "tmax", "prcp", "wspd", "pres"]].values.reshape(1, -1)
        future_features = np.append(last_known_data, day_of_year).reshape(1, -1)
        
        prediction = model.predict(future_features)[0]
        fahrenheit = (prediction * 9/5) + 32
        print(f"Predicted Avg Temp for {target_date.date()}: {fahrenheit:.2f} °F")
        print(f"Predicted Avg Temp for {target_date.date()}: {prediction:.2f} °C")
        return prediction
    
    # Example usage:
    future_date = "2025-03-08"  # Change this date to test different predictions
    predict_future_date(future_date)
else:
    print("Not enough data to train the model.")
