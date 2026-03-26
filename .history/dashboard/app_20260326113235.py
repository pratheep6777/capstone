import streamlit as st
import pandas as pd

from preprocessing.cleaner import DataCleaner
from models.predictor import ScorePredictor
from visualization.charts import Charts
from utils.file_manager import FileManager

# Page config (must be at top)
st.set_page_config(page_title="Smart Student Productivity Analyzer", layout="wide")

# Load and prepare data
cleaner = DataCleaner("data/student_lifestyle.csv")
data = cleaner.load()
data = cleaner.clean(data)

X = data.drop("score", axis=1)
y = data["score"]

model = ScorePredictor()
model.train(X, y)

charts = Charts()
files = FileManager()

# Styling
st.markdown(
    """
    <style>
    .main {
        background-color: #f0f2f6;
        background-image: linear-gradient(to bottom right, #ffffff, #d4e6f1);
        color: #333333;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Title
st.title("📊 Smart Student Productivity Analyzer")
st.markdown("Analyze and predict student productivity based on lifestyle and study habits.")

# Sidebar
menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Dataset Explorer", "Visualizations", "Prediction", "System Info", "Help"]
)

# ---------------- DASHBOARD ----------------
if menu == "Dashboard":
    st.subheader("Dashboard Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students", len(data))
    col2.metric("Average Score", f"{data['score'].mean():.2f}")
    col3.metric("Top Score", data['score'].max())

    st.subheader("Key Insights")
    st.write("Explore the key insights from the dataset.")

# ---------------- DATASET ----------------
elif menu == "Dataset Explorer":
    st.subheader("Dataset Preview")
    st.dataframe(data)

    st.subheader("Basic Statistics")
    st.write(data.describe())

    st.subheader("Upload Your Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        new_data = pd.read_csv(uploaded_file)
        st.dataframe(new_data)

# ---------------- VISUALIZATION ----------------
elif menu == "Visualizations":
    st.subheader("Data Visualizations")

    tab1, tab2, tab3 = st.tabs(["Correlation Heatmap", "Study vs Score", "Lifestyle Impact"])

    with tab1:
        fig1 = charts.heatmap(data)
        st.pyplot(fig1)

    with tab2:
        fig2 = charts.scatter(data)
        st.pyplot(fig2)

    with tab3:
        fig3 = charts.lifestyle_chart(data)
        st.pyplot(fig3)

    st.subheader("Filter Data")

    min_score = st.slider(
        "Minimum Score",
        int(data["score"].min()),
        int(data["score"].max()),
        int(data["score"].min())
    )

    filtered_data = data[data["score"] >= min_score]
    st.dataframe(filtered_data)

# ---------------- PREDICTION ----------------
elif menu == "Prediction":
    st.subheader("Predict Student Score")

    study_hours = st.number_input("Study Hours", 0.0, 12.0, step=0.5)
    sleep_hours = st.number_input("Sleep Hours", 0.0, 12.0, step=0.5)
    exercise_hours = st.number_input("Exercise Hours", 0.0, 5.0, step=0.5)
    social_media_hours = st.number_input("Social Media Hours", 0.0, 10.0, step=0.5)

    if st.button("Predict"):
        input_data = pd.DataFrame({
            "study_hours": [study_hours],
            "sleep_hours": [sleep_hours],
            "exercise_hours": [exercise_hours],
            "social_media_hours": [social_media_hours]
        })

        prediction = model.predict(input_data)

        st.success(f"Predicted Score: {prediction[0]:.2f}")

# ---------------- SYSTEM INFO ----------------
elif menu == "System Info":
    st.subheader("System Information")

    st.write("Files in Data Folder:")
    st.write(files.show_files("data"))

    st.write("Total Files:")
    st.write(files.file_count("data"))

# ---------------- HELP ----------------
elif menu == "Help":
    st.subheader("Help and Documentation")

    st.markdown(
        """
        - **Dashboard** → Overview of dataset  
        - **Dataset Explorer** → View dataset & statistics  
        - **Visualizations** → Graphs & analysis  
        - **Prediction** → Predict student score  
        - **System Info** → File management  
        - **Help** → Guide for using app  
        """
    )