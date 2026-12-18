import pandas as pd

# Load cleaned dataset
data = pd.read_csv("data/cleaned_reviews.csv")

# Display dataset
print("Cleaned Dataset:")
print(data.head())

# Separate input and output
X = data["cleaned_review"]
y = data["sentiment"]

print("\nInput Reviews:")
print(X)

print("\nSentiment Labels:")
print(y)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Convert text into numerical values
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Create Machine Learning model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_tfidf, y)

print("\nModel trained successfully!")

# Save the model and vectorizer
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model saved successfully!")