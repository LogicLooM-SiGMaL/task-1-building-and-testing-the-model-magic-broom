import pandas as pd
import numpy as np
import re
import string
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Stopwords (custom)
stop_words = {
    'a', 'an', 'the', 'and', 'or', 'but', 'if', 'while', 'of', 'at', 'by', 'for',
    'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before',
    'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off',
    'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
    'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most',
    'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'than', 'too', 'very', 'can', 'will', 'just', 'don', 'should', 'now'
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)  # remove digits
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Load training data
train = pd.read_csv("train.csv")
train["combined"] = train["title"].astype(str) + " " + train["text"].astype(str)
train["clean_text"] = train["combined"].apply(clean_text)

# Encode hazard labels
hazard_le = LabelEncoder()
train["hazard_encoded"] = hazard_le.fit_transform(train["hazard-type"])

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train["clean_text"])
y_train = train["hazard_encoded"]

# Train logistic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Load test data (ID + title + text, no labels)
test = pd.read_csv("test.csv")  # Make sure this file exists
test["combined"] = test["title"].astype(str) + " " + test["text"].astype(str)
test["clean_text"] = test["combined"].apply(clean_text)
X_test = vectorizer.transform(test["clean_text"])

# Predict hazard categories
hazard_preds_encoded = model.predict(X_test)
hazard_preds = hazard_le.inverse_transform(hazard_preds_encoded)

# Save to preds.csv
submission = pd.DataFrame({
    "ID": test["ID"],
    "hazard": hazard_preds
})
submission.to_csv("preds.csv", index=False)
print("✅ preds.csv generated in required format.")
# Please write your code for the best performing system here ...
