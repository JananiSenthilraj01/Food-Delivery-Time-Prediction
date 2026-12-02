
import pandas as pd
import numpy as np
import joblib
import json

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("Food_Delivery_Times.csv")
df = df.dropna(subset=["Delivery_Time_min"])

# 2. Select features and target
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

X = df[numeric_features + categorical_features]
y = df["Delivery_Time_min"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Preprocessing
numeric_transformer = SimpleImputer(strategy="mean")

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 5. Define models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

# 6. Compare models
cv = KFold(n_splits=5, shuffle=True, random_state=42)

comparison = []
best_score = float("inf")
best_name = None
best_model = None

print("\nComparing models...")

for name, algorithm in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    cv_mae = -scores.mean()

    comparison.append({
        "Model": name,
        "Cross_Validation_MAE": round(float(cv_mae), 4)
    })

    print(name, "MAE:", round(cv_mae, 4))

    if cv_mae < best_score:
        best_score = cv_mae
        best_name = name
        best_model = pipeline

# 7. Train selected model
print("\nSelected model:", best_name)

best_model.fit(X_train, y_train)

# 8. Evaluate model
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

metrics = {
    "best_model": best_name,
    "mae": round(float(mae), 4),
    "mse": round(float(mse), 4),
    "rmse": round(float(rmse), 4),
    "r2": round(float(r2), 4),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test))
}

# 9. Save model
joblib.dump(best_model, "food_delivery_model.pkl")

# 10. Save metrics
with open("model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# 11. Save model comparison
comparison_df = pd.DataFrame(comparison)
comparison_df.to_csv("model_comparison.csv", index=False)

# 12. Save actual vs predicted values
prediction_results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

prediction_results.to_csv("prediction_results.csv", index=False)

print("\nMODEL EVALUATION")
print(metrics)
print("\nAll model files saved successfully!")
