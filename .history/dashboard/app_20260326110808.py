import streamlit as st
import pandas as pd

from preprocessing.cleaner import DataCleaner
from models.predictor import ScorePredictor
from visualization.charts import Charts
from utils.file_manager import FileManager

cleaner = DataCleaner("data/student_lifestyle.csv")
data = cleaner.load()
data = cleaner.clean(data)

X = data.drop("score",axis=1)
y = data["score"]

model = ScorePredictor()
model.train(X,y)

charts = Charts()
files = FileManager()

st.title("Smart Student Productivity Analyzer")

menu = st.sidebar.selectbox(
    "Navigation",
    ["Dataset Explorer","Visualizations","Prediction","System Info"]
)

if menu == "Dataset Explorer":

    st.subheader("Dataset Preview")
    st.dataframe(data)

    st.subheader("Basic Statistics")
    st.write(data.describe())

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

elif menu == "Prediction":

    st.subheader("Predict Student Score")

    study = st.slider("Study Hours",0,12)
    sleep = st.slider("Sleep Hours",0,10)
    exercise = st.slider("Exercise Hours",0,5)
    social = st.slider("Social Media Hours",0,10)

    if st.button("Predict"):

        result = model.predict([[study,sleep,exercise,social]])

        st.success(f"Predicted Score: {round(result[0],2)}")

elif menu == "System Info":

    st.subheader("Project File Manager")

    st.write("Files in Data Folder:")
    st.write(files.show_files("data"))

    st.write("Total Files:")
    st.write(files.file_count("data"))