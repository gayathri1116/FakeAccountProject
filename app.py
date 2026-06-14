import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
# PAGE CONFIG
st.set_page_config(page_title="Fake Account Detector", page_icon="📱", layout="wide")
st.markdown("<h1 style='text-align:center;'>📱 Fake Instagram Account Detector</h1>", unsafe_allow_html=True)
st.markdown("---")
# LOAD DATA
df = pd.read_csv("instagram_fake_dataset.csv")
X = df.drop("fake", axis=1)
y = df["fake"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
# LAYOUT
col1, col2 = st.columns(2)
with col1:
    st.subheader("🔢 Enter Account Details")
    followers = st.number_input("Followers", min_value=0)
    following = st.number_input("Following", min_value=0)
    posts = st.number_input("Posts", min_value=0)
    is_private = st.selectbox("Private Account?", [0, 1])
    bio_length = st.number_input("Bio Length", min_value=0)
    username_length = st.number_input("Username Length", min_value=1)
    has_numbers = st.selectbox("Username has numbers?", [0, 1])
    ratio = followers / (following + 1)

    if st.button("🔍 Analyze Account"):

        input_data = np.array([[
            followers, following, posts,
            is_private, bio_length,
            username_length, has_numbers, ratio
        ]])

        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        st.markdown("---")

        if prediction == 1:
            st.error(f"❌ Fake Account Detected\n\nConfidence: {round(prob*100,2)}%")
        else:
            st.success(f"✅ Real Account\n\nConfidence: {round((1-prob)*100,2)}%")

with col2:
    st.subheader("📊 Model Performance")

    st.metric("Accuracy", f"{round(accuracy*100,2)}%")

    st.write("Confusion Matrix:")
    st.write(cm)

    st.write("Fake vs Real Distribution")
    st.bar_chart(df["fake"].value_counts())
# DATA PREVIEW
st.markdown("---")
st.subheader("📁 Dataset Preview")
st.dataframe(df)
# FOOTER
st.markdown("---")
st.markdown("<center>Developed using Machine Learning & Streamlit 🚀</center>", unsafe_allow_html=True)