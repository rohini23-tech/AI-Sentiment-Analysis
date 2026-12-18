# AI Sentiment Analysis Dashboard

An AI-powered Sentiment Analysis Dashboard built using Python and Machine Learning to classify text reviews into Positive, Negative, and Neutral sentiments.


## 📸 Project Screenshots

### Dashboard Overview
![Dashboard](screenshots/dashboard1.png)

### Sentiment Analysis
![Sentiment Analysis](screenshots/dashboard2.png)

### Prediction History
![Prediction History](screenshots/dashboard3.png)


## 🚀 Features

- Analyze text reviews instantly.
- Predict Positive, Negative, and Neutral sentiments.
- Machine Learning model using Logistic Regression.
- TF-IDF text vectorization.
- Interactive dashboard using Streamlit.
- Prediction history saved in CSV format.
- Dark-themed professional user interface.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## 📂 Project Structure

```text
AI-Sentiment-Analysis/
│
├── app.py
├── train_model.py
├── predict.py
├── text_cleaning.py
├── clean_dataset.py
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── prediction_history.csv
├── data/
│   ├── reviews.csv
│   └── cleaned_reviews.csv
├── .gitignore
└── README.md
```

## ⚙️ Installation

1. Clone the repository:

```bash
git clone https://github.com/rohini23-tech/AI-Sentiment-Analysis.git
```

2. Open the project folder:

```bash
cd AI-Sentiment-Analysis
```

3. Install dependencies:

```bash
pip install pandas numpy scikit-learn streamlit matplotlib seaborn joblib
```

4. Run the dashboard:

```bash
streamlit run app.py
```

## 🤖 Machine Learning Model

- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF
- Task: Text Sentiment Classification
- Output: Positive, Negative, Neutral

## 👩‍💻 Author

**Rohini Bhujbal**

GitHub: https://github.com/rohini23-tech