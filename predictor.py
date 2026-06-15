import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

print("=== Student Performance Predictor ===")

study_hours = float(input("Study Hours Per Day: "))
attendance = float(input("Attendance Percentage: "))
sleep = float(input("Sleep Hours: "))
social = float(input("Social Media Hours: "))
previous = float(input("Previous Exam Score: "))
participation = int(input("Participation (0=No, 1=Yes): "))
internet = float(input("Internet Usage Hours: "))

data = pd.DataFrame({
    "StudyHoursPerDay": [study_hours],
    "AttendancePercentage": [attendance],
    "SleepHours": [sleep],
    "SocialMediaHours": [social],
    "PreviousExamScore": [previous],
    "ParticipationInActivities": [participation],
    "InternetUsageHours": [internet]
})

prediction = model.predict(data)

print("\nPredicted Final Exam Score:", round(prediction[0], 2))