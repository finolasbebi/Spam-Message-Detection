import streamlit as st
import joblib

# Load trained model
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="Spam Message Detection",
    page_icon="📩"
)

st.title("📩 Spam Message Detection")
st.write("Enter your SMS message below.")

# User input
message = st.text_area("Enter your message:")

# Prediction
if st.button("Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        message_tfidf = vectorizer.transform([message])
        prediction = model.predict(message_tfidf)

        if prediction[0] == 1:
            st.error("⚠️ This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")
