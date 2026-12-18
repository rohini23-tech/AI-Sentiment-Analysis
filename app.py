import streamlit as st
import pandas as pd
import joblib
import os

# Create history file if it does not exist
history_file = "prediction_history.csv"

if not os.path.exists(history_file):
    pd.DataFrame(
        columns=["Review", "Sentiment"]
    ).to_csv(history_file, index=False)

st.set_page_config(
    page_title="Sentiment AI Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load ML model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Load dataset
data = pd.read_csv("data/cleaned_reviews.csv")

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #0b1020;
    color: #f1f5f9;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3 {
    color: #f8fafc !important;
}
[data-testid="stMetric"] {
    background: #171f35;
    padding: 20px;
    border: 1px solid #293653;
    border-radius: 15px;
}
.stTextArea textarea {
    background-color: #171f35;
    color: white;
    border-radius: 12px;
}
.stButton button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("✦ Sentiment AI")
    st.caption("INTELLIGENCE PLATFORM")
    st.divider()
    st.write("📊 Dashboard")
    st.write("🤖 Sentiment Analyzer")
    st.write("📈 Analytics")
    st.divider()
    st.caption("Built with Python & ML")

# Header
st.title("📊 AI Sentiment Analysis")
st.write("Understand customer opinions with Machine Learning.")
st.divider()

# Metrics
total = len(data)
positive = (data["sentiment"] == "positive").sum()
negative = (data["sentiment"] == "negative").sum()
neutral = (data["sentiment"] == "neutral").sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Reviews", total)
c2.metric("😊 Positive", positive)
c3.metric("😞 Negative", negative)
c4.metric("😐 Neutral", neutral)

st.divider()

# Main sections
left, right = st.columns([1.5, 1])

with left:
    st.subheader("🤖 Sentiment Analyzer")
    review = st.text_area(
        "Enter customer review",
        placeholder="Example: This product is amazing!",
        height=150
    )
    if st.button("✨ Analyze Sentiment", use_container_width=True):
            if review.strip():
                review_tfidf = vectorizer.transform([review])
                prediction = model.predict(review_tfidf)[0]

                new_record = pd.DataFrame({
                    "Review": [review],
                    "Sentiment": [prediction]
                })

                new_record.to_csv(
                    history_file,
                    mode="a",
                    header=False,
                    index=False
                )

                st.success("Prediction saved to history!")
                st.session_state["prediction"] = prediction
                st.session_state["review"] = review

            else:
                st.warning("Please enter a review.")
    if "prediction" in st.session_state:
        st.subheader("Prediction Result")
        result = st.session_state["prediction"]

        if result == "positive":
            st.success("😊 Positive Sentiment")
        elif result == "negative":
            st.error("😞 Negative Sentiment")
        else:
            st.info("😐 Neutral Sentiment")

        st.write("Review:", st.session_state["review"])

with right:
    st.subheader("📈 Sentiment Distribution")

    chart_data = pd.DataFrame({
        "Sentiment": ["Positive", "Negative", "Neutral"],
        "Reviews": [positive, negative, neutral]
    })

    st.bar_chart(
        chart_data.set_index("Sentiment")
    )

    st.caption("Distribution of reviews in your sample dataset.")

st.divider()

st.caption("AI Sentiment Analysis Dashboard | Python • Scikit-learn • Streamlit")
st.divider()

st.subheader("📜 Prediction History")

if os.path.exists(history_file):
    history_df = pd.read_csv(history_file)
    st.dataframe(history_df, use_container_width=True)
if st.button("🗑️ Clear History"):
    pd.DataFrame(
        columns=["Review", "Sentiment"]
    ).to_csv(history_file, index=False)

    st.success("History cleared successfully!")
    st.rerun()
    