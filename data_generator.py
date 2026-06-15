print("Program Started")
import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

study_hours = np.random.randint(1, 8, n)
attendance = np.random.randint(50, 101, n)
sleep_hours = np.random.randint(4, 10, n)
social_media = np.random.randint(1, 8, n)
previous_score = np.random.randint(40, 100, n)
participation = np.random.randint(0, 2, n)
internet_usage = np.random.randint(1, 10, n)

final_score = (
    study_hours * 5
    + attendance * 0.3
    + sleep_hours * 2
    - social_media * 2
    + previous_score * 0.5
    + participation * 5
    + np.random.randint(-5, 6, n)
)

final_score = np.clip(final_score, 0, 100)

df = pd.DataFrame({
    "StudyHoursPerDay": study_hours,
    "AttendancePercentage": attendance,
    "SleepHours": sleep_hours,
    "SocialMediaHours": social_media,
    "PreviousExamScore": previous_score,
    "ParticipationInActivities": participation,
    "InternetUsageHours": internet_usage,
    "FinalExamScore": final_score
})

df.to_csv("students.csv", index=False)

print("Dataset created successfully!")