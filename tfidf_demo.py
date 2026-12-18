from sklearn.feature_extraction.text import TfidfVectorizer

# Sample reviews
reviews = [
    "amazing product",
    "poor product",
    "amazing quality"
]

# Create TF-IDF object
vectorizer = TfidfVectorizer()

# Convert text into numbers
result = vectorizer.fit_transform(reviews)

# Display words
print("Words:")
print(vectorizer.get_feature_names_out())

# Display numerical values
print("\nTF-IDF Values:")
print(result.toarray())