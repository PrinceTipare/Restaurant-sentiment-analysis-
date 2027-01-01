# 📦 NLP Sentiment Analysis for Restaurant Reviews (Interactive Version)

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 📥 Dataset
data = {
    "Review": [
        "The food was great and the service was excellent.",
        "Worst experience ever. The waiter was rude.",
        "Amazing ambiance and delicious food!",
        "Not worth the price. Totally disappointed.",
        "I love the pasta here, it's always fresh.",
        "Very bad service. I had to wait for an hour.",
        "Great food but the place was too noisy.",
        "Absolutely fantastic! Highly recommend it.",
        "Terrible food. Will never come back.",
        "Wonderful staff and quick service!"
    ],
    "Liked": [1, 0, 1, 0, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# 🔄 Preprocessing
nltk.download('stopwords')
ps = PorterStemmer()
corpus = []

for review in df['Review']:
    review = re.sub('[^a-zA-Z]', ' ', review)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
    corpus.append(' '.join(review))

# 🔢 Features
cv = CountVectorizer(max_features=1500)
X = cv.fit_transform(corpus).toarray()
y = df['Liked'].values

# 🧠 Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
model = MultinomialNB()
model.fit(X_train, y_train)

# 📊 Evaluation
y_pred = model.predict(X_test)
print("\n✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# 🔮 Predict Function
def predict_review_sentiment(new_review):
    review = re.sub('[^a-zA-Z]', ' ', new_review)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
    review = ' '.join(review)
    vect = cv.transform([review]).toarray()
    prediction = model.predict(vect)
    return 'Positive 😀' if prediction[0] == 1 else 'Negative 😞'

# 👤 User input
while True:
    user_input = input("\nEnter a restaurant review (or type 'exit' to quit):\n> ")
    if user_input.lower() == 'exit':
        print("Goodbye!")
        break
    sentiment = predict_review_sentiment(user_input)
    print("Predicted Sentiment:", sentiment)
