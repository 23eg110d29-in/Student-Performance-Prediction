import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load dataset
df = pd.read_csv("students.csv")

# Features
X = df[
    [
        "StudyHoursPerDay",
        "AttendancePercentage",
        "SleepHours",
        "SocialMediaHours",
        "PreviousExamScore",
        "ParticipationInActivities",
        "InternetUsageHours"
    ]
]

# Target
y = df["FinalExamScore"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("MAE:", round(mae,2))
print("RMSE:", round(rmse,2))
print("R2 Score:", round(r2,2))

# Save model
joblib.dump(model, "model.pkl")

print("Model Saved Successfully!")