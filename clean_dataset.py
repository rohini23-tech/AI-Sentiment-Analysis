import pandas as pd
import re

# Load dataset
data = pd.read_csv("data/reviews.csv")

# Create a cleaning function
def clean_text(text):

    # Convert into lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra spaces
    text = " ".join(text.split())

    return text


# Apply cleaning to all reviews
data["cleaned_review"] = data["review"].apply(clean_text)

# Display original and cleaned reviews
print(data[["review", "cleaned_review"]])

# Save cleaned dataset
data.to_csv("data/cleaned_reviews.csv", index=False)

print("\nCleaned dataset saved successfully!")