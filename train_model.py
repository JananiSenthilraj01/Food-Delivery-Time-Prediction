import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

print("Libraries imported successfully!")
df = pd.read_csv("Food_Delivery_Times.csv")

print("Dataset loaded successfully!")
print(df.head())
print("Dataset shape:", df.shape)
print(df.isnull().sum())
print("Weather:", df["Weather"].unique())
print("Traffic:", df["Traffic_Level"].unique())
print("Time:", df["Time_of_Day"].unique())
print("Vehicle:", df["Vehicle_Type"].unique())
# Select input features
X = df[
    [
        "Distance_km",
        "Weather",
        "Traffic_Level",
        "Time_of_Day",
        "Vehicle_Type",
        "Preparation_Time_min",
        "Courier_Experience_yrs"
    ]
]

# Select the value we want to predict
y = df["Delivery_Time_min"]

print("Features and target separated!")
print("X shape:", X.shape)
print("y shape:", y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Dataset split successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Running file:", __file__)
print("Split section reached!")
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Dataset split successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
# Define numerical and categorical columns
numeric_features = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs"
]

categorical_features = [
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type"
]

# Handle missing numerical values
numeric_transformer = SimpleImputer(strategy="mean")

# Handle missing categorical values and encode them
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing systems
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("Preprocessing system created successfully!")
# Create the machine learning model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", GradientBoostingRegressor(random_state=42))
])

print("Gradient Boosting model created successfully!")
# Define numerical and categorical columns
numeric_features = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs"
]

categorical_features = [
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type"
]

# Handle missing numerical values
numeric_transformer = SimpleImputer(strategy="mean")

# Handle missing categorical values
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("Preprocessing system created successfully!")
# Create the machine learning model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", GradientBoostingRegressor(random_state=42))
])

print("Gradient Boosting model created successfully!")
# Train the model
model.fit(X_train, y_train)

print("Model training completed!")

# Predict delivery times for test data
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save the trained model
joblib.dump(model, "food_delivery_model.pkl")

print("Model saved successfully!")
# Train the model
model.fit(X_train, y_train)

print("Model training completed successfully!")