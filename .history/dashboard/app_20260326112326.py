import streamlit as st
import pandas as pd

from preprocessing.cleaner import DataCleaner
from models.predictor import ScorePredictor
from visualization.charts import Charts
from utils.file_manager import FileManager

# Initialize components
cleaner = DataCleaner("data/student_lifestyle.csv")
data = cleaner.load()
data = cleaner.clean(data)

X = data.drop("score", axis=1)
y = data["score"]

model = ScorePredictor()
model.train(X, y)

charts = Charts()
files = FileManager()

# App title and description
st.set_page_config(page_title="Smart Student Productivity Analyzer", layout="wide")
st.title("📊 Smart Student Productivity Analyzer")
st.markdown("Analyze and predict student productivity based on lifestyle and study habits.")

# Sidebar navigation
menu = st.sidebar.radio(
    "Navigation",
    ["Dataset Explorer", "Visualizations", "Prediction", "System Info", "Help"]
)

# Dataset Explorer
if menu == "Dataset Explorer":
    st.subheader("Dataset Preview")
    st.dataframe(data)

    st.subheader("Basic Statistics")
    st.write(data.describe())

    # Upload new dataset
    st.subheader("Upload Your Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        new_data = pd.read_csv(uploaded_file)
        st.dataframe(new_data)

# Visualizations
elif menu == "Visualizations":
    st.subheader("Correlation Heatmap")
    fig1 = charts.heatmap(data)
    st.pyplot(fig1)

    st.subheader("Study vs Score")
    fig2 = charts.scatter(data)
    st.pyplot(fig2)

    st.subheader("Lifestyle Impact")
    fig3 = charts.lifestyle_chart(data)
    st.pyplot(fig3)

    # Add filters
    st.subheader("Filter Data")
    min_score = st.slider("Minimum Score", int(data["score"].min()), int(data["score"].max()), int(data["score"].min()))
    filtered_data = data[data["score"] >= min_score]
    st.dataframe(filtered_data)

# Prediction
elif menu == "Prediction":
    st.subheader("Predict Student Score")

    # Input features
    study_hours = st.number_input("Study Hours", min_value=0.0, max_value=24.0, step=0.5)
    sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, step=0.5)
    exercise = st.selectbox("Exercise Regularly?", ["Yes", "No"])

    # Predict
    if st.button("Predict"):
        input_data = pd.DataFrame({
            "study_hours": [study_hours],
            "sleep_hours": [sleep_hours],
            "exercise": [1 if exercise == "Yes" else 0]
        })
        prediction = model.predict(input_data)
        st.success(f"Predicted Score: {prediction[0]:.2f}")

# System Info
elif menu == "System Info":
    st.subheader("System Information")
    st.text("This section provides system-related information.")

# Help Section
elif menu == "Help":
    st.subheader("Help and Documentation")
    st.markdown(
        """
        - **Dataset Explorer**: View and analyze the dataset.
        - **Visualizations**: Explore data visualizations.
        - **Prediction**: Predict student scores based on input features.
        - **System Info**: View system-related information.
        - **Help**: Get guidance on using the app.
        """
    )