import joblib

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

print("AI Sentiment Analysis")
print("--------------------")

review = input("Enter your review: ")

review_tfidf = vectorizer.transform([review])

prediction = model.predict(review_tfidf)

print("\nYour Review:", review)
print("Predicted Sentiment:", prediction[0])