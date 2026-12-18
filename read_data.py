import pandas as pd

# Read the CSV dataset
data = pd.read_csv("data/reviews.csv")

# Display the dataset
print(data)

# Display first 5 rows
print("\nFirst 5 Reviews:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
data.info()

# Count total reviews
print("Total Reviews:", len(data))

# Count each sentiment
print("\nSentiment Counts:")
print(data["sentiment"].value_counts())