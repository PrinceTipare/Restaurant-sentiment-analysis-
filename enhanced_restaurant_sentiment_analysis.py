# 🧠 Enhanced NLP Sentiment Analysis for Restaurant Reviews

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Init
nltk.download('stopwords')
ps = PorterStemmer()

# Sample dataset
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
print("\n📦 Original Dataset:")
print(df)

# Plot distribution
df['Liked'].value_counts().plot(kind='bar', color=['red', 'green'], title="Sentiment Distribution")
plt.xticks([0, 1], ['Negative', 'Positive'])
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Preprocessing
def preprocess_reviews(reviews):
    corpus = []
    for review in reviews:
        review = re.sub('[^a-zA-Z]', ' ', review)
        review = review.lower().split()
        review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
        corpus.append(' '.join(review))
    return corpus

corpus = preprocess_reviews(df['Review'])

# Show processed
print("\n🧹 Processed Reviews:")
for i, review in enumerate(corpus):
    print(f"{i+1}. {review}")

# Vectorization
cv = CountVectorizer(max_features=1500)
X = cv.fit_transform(corpus).toarray()
y = df['Liked'].values

# Train function
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("\n✅ Model trained.")
    print("🎯 Accuracy:", accuracy_score(y_test, y_pred))
    print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
    return model

model = train_model(X, y)

# Predict function
def predict_review_sentiment(new_review):
    review = re.sub('[^a-zA-Z]', ' ', new_review)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
    review = ' '.join(review)
    vect = cv.transform([review]).toarray()
    prediction = model.predict(vect)
    return 'Positive 😀' if prediction[0] == 1 else 'Negative 😞', prediction[0]

# Store results
predicted_reviews = []

# Menu loop
while True:
    print("\n📝 Options:")
    print("1. Test a new review")
    print("2. Retrain model")
    print("3. Export predictions to CSV")
    print("4. Exit")
    choice = input("Enter your choice (1-4): ")

    if choice == '1':
        user_review = input("\nEnter a restaurant review:\n> ")
        label, raw = predict_review_sentiment(user_review)
        print("Predicted Sentiment:", label)
        predicted_reviews.append({"Review": user_review, "Sentiment": label})
    elif choice == '2':
        print("🔄 Retraining model...")
        model = train_model(X, y)
    elif choice == '3':
        if predicted_reviews:
            output_df = pd.DataFrame(predicted_reviews)
            output_df.to_csv("predicted_reviews.csv", index=False)
            print("✅ Predictions saved to predicted_reviews.csv")
        else:
            print("⚠️ No predictions to save.")
    elif choice == '4':
        print("👋 Exiting. Thank you!")
        break
    else:
        print("❌ Invalid choice. Please try again.")
