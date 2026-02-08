import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Dataset load
data = pd.read_csv("news.csv")   # columns: text, label

# Split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42
)

# Vectorizer
tfidf = TfidfVectorizer(stop_words="english", max_df=0.7)

X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)

# Logistic Regression Model
model = LogisticRegression()

model.fit(X_train, y_train)

# Save Model + Vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))

print("Model trained & saved!")
