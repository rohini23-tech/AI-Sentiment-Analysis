import re

# Original customer review
text = "AMAZING Product!!! I LOVE IT 😊"

# Convert text into lowercase
text = text.lower()

# Remove punctuation and special characters
text = re.sub(r'[^a-zA-Z\s]', '', text)

# Remove extra spaces
text = " ".join(text.split())

# Display cleaned text
print("Cleaned Review:", text)