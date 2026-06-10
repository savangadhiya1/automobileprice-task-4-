import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("Automobile_data.csv")
print("--- Initial Data Information ---")
print(df.head())


df.replace("?", np.nan, inplace=True)

# Convert numerical columns stored as text to numeric data types
num_cols = [
    "normalized-losses",
    "bore",
    "stroke",
    "horsepower",
    "peak-rpm",
    "price",
]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")


for col in num_cols:
    df[col] = df[col].fillna(df[col].median())


cat_cols_with_nan = df.columns[df.isnull().any()]
for col in cat_cols_with_nan:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nRemaining Missing Values:", df.isnull().sum().sum())


X = df.drop("price", axis=1)
y = df["price"]


categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)


X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 1. Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)

# 2. Random Forest Regressor Model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)



def check_performance(predictions, actual, model_name):
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions)

    print(f"\n===== {model_name} Performance =====")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
    print(f"Model Accuracy (R² Score): {r2:.4f}")


# Print performance metrics for both models
check_performance(lr_pred, y_test, "Linear Regression")
check_performance(rf_pred, y_test, "Random Forest Regressor")
