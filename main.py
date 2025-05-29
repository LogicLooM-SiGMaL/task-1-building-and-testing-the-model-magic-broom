import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# Hardcoded English stopwords
stop_words = set("""
a about above after again against all am an and any are aren't as at be because been before being below between both but by 
can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't 
have haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is 
isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves 
out over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves 
then there there's these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd 
we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's with won't would 
wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# Load data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Combine and clean text
train['combined'] = train['title'].astype(str) + ' ' + train['text'].astype(str)
test['combined'] = test['title'].astype(str) + ' ' + test['text'].astype(str)

train['clean_text'] = train['combined'].apply(clean_text)
test['clean_text'] = test['combined'].apply(clean_text)

# Encode hazard labels
hazard_le = LabelEncoder()
train['hazard_encoded'] = hazard_le.fit_transform(train['hazard-type'])

# TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(train['clean_text'])
X_test = vectorizer.transform(test['clean_text'])

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, train['hazard_encoded'])

# Predict hazard types for test data
hazard_preds = model.predict(X_test)
hazard_labels = hazard_le.inverse_transform(hazard_preds)

# Create preds.csv
submission = pd.DataFrame({
    'ID': test['ID'],
    'hazard': hazard_labels
})
submission.to_csv("preds.csv", index=False)
print("✅ preds.csv generated successfully.")
