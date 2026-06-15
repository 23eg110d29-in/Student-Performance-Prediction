import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
model = joblib.load("model.pkl")
df = pd.read_csv("students.csv")
st.title("🎓 Student Performance Analysis & Prediction System")
st.write(
    "This Machine Learning application predicts student final exam scores based on academic and lifestyle factors."
)
st.sidebar.title("📊 Model Performance")

st.sidebar.success("R² Score: 0.87")
st.sidebar.success("MAE: 3.62")
st.sidebar.success("RMSE: 4.60")
st.sidebar.markdown("---")
st.sidebar.subheader("Project Info")
st.sidebar.write("Student Performance Prediction System")
st.sidebar.write("Algorithm: Random Forest Regressor")
st.sidebar.write("Dataset Size: 1000 Records")


if st.checkbox("Show Dataset"):
    st.dataframe(df.head(20))




st.header("🎯 Student Score Prediction")

st.write("Enter Student Details")

study_hours = st.number_input(
    "Study Hours Per Day",
    min_value=0.0,
    max_value=12.0,
    value=5.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0,
    max_value=100.0,
    value=80.0
)

sleep = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=12.0,
    value=7.0
)

social = st.number_input(
    "Social Media Hours",
    min_value=0.0,
    max_value=12.0,
    value=2.0
)

previous = st.number_input(
    "Previous Exam Score",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)

participation = st.selectbox(
    "Participation In Activities",
    [0, 1]
)

internet = st.number_input(
    "Internet Usage Hours",
    min_value=0.0,
    max_value=24.0,
    value=4.0
)

if st.button("Predict Score"):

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

    score = round(prediction[0], 2)

    st.success(f"Predicted Final Exam Score: {score}")

    if score >= 90:
        st.info("Performance Level: Excellent")
    elif score >= 75:
        st.info("Performance Level: Good")
    elif score >= 50:
        st.info("Performance Level: Average")
    else:
        st.info("Performance Level: Needs Improvement")
st.header("📈 Data Analysis Dashboard")
st.subheader("📊 Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8, 5))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)
st.subheader("📋 Dataset Summary")
st.write(df.describe())
st.subheader("⭐ Feature Importance")

importance = model.feature_importances_

features = [
    "StudyHoursPerDay",
    "AttendancePercentage",
    "SleepHours",
    "SocialMediaHours",
    "PreviousExamScore",
    "ParticipationInActivities",
    "InternetUsageHours"
]

fig3, ax3 = plt.subplots(figsize=(8,5))

ax3.barh(features, importance)

ax3.set_title("Feature Importance")

st.pyplot(fig3)

st.subheader("📈 Study Hours vs Final Exam Score")

fig2, ax2 = plt.subplots(figsize=(8,5))

ax2.scatter(
    df["StudyHoursPerDay"],
    df["FinalExamScore"]
)

ax2.set_xlabel("Study Hours Per Day")
ax2.set_ylabel("Final Exam Score")
ax2.set_title("Study Hours vs Final Exam Score")

st.pyplot(fig2)
st.markdown("---")

st.caption(
    "Developed using Python, Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn and Streamlit"
)


