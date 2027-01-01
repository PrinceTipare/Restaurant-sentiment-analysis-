import streamlit as st
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Download stopwords
nltk.download('stopwords')

# Page config
st.set_page_config(page_title="🍽️ Restaurant Sentiment Analyzer", layout="centered", page_icon="🍲")

# Styling
st.markdown("""
    <style>
    .main {
        background-color: #faf3e0;
        color: #333;
        font-family: 'Segoe UI', sans-serif;
    }
    .stButton button {
        background-color: #ff914d;
        color: white;
        border-radius: 10px;
        padding: 10px 20px;
    }
    </style>
""", unsafe_allow_html=True)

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

# Text preprocessing
ps = PorterStemmer()
def preprocess_text(text):
    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
    return ' '.join(review)

corpus = [preprocess_text(review) for review in df['Review']]
cv = CountVectorizer(max_features=1500)
X = cv.fit_transform(corpus).toarray()
y = df['Liked'].values
model = MultinomialNB()
model.fit(X, y)

# Sidebar
st.sidebar.title("📊 Insights")
st.sidebar.markdown("### Sentiment Distribution")
sentiment_counts = df['Liked'].value_counts()
labels = ['Positive 😀', 'Negative 😞']
fig, ax = plt.subplots()
sns.barplot(x=labels, y=sentiment_counts.values, palette="pastel", ax=ax)
ax.set_ylabel("Number of Reviews")
st.sidebar.pyplot(fig)

# Main interface
st.title("🍲 Restaurant Sentiment Analyzer")
st.markdown("Use this app to analyze restaurant reviews and get instant feedback on sentiment.")

tabs = st.tabs(["🔍 Analyze Review", "📁 Upload Reviews", "📈 Show Dataset"])

# Tab 1: Analyze Single Review
with tabs[0]:
    user_input = st.text_area("Enter a restaurant review:")
    if st.button("Predict Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter a review first.")
        else:
            processed = preprocess_text(user_input)
            vect = cv.transform([processed]).toarray()
            pred = model.predict(vect)[0]
            if pred == 1:
                st.success("✅ This is a Positive Review!")
                st.balloons()
            else:
                st.error("❌ This is a Negative Review.")

# Tab 2: Upload CSV for Bulk Prediction
with tabs[1]:
    st.markdown("Upload a CSV file with a column named **Review**:")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file:
        uploaded_df = pd.read_csv(uploaded_file)
        if "Review" not in uploaded_df.columns:
            st.error("The uploaded file must contain a 'Review' column.")
        else:
            uploaded_df['Processed'] = uploaded_df['Review'].apply(preprocess_text)
            transformed = cv.transform(uploaded_df['Processed']).toarray()
            uploaded_df['Sentiment'] = model.predict(transformed)
            uploaded_df['Sentiment_Label'] = uploaded_df['Sentiment'].apply(lambda x: "Positive 😀" if x == 1 else "Negative 😞")
            st.write(uploaded_df[['Review', 'Sentiment_Label']])
            st.download_button("📥 Download Predictions", uploaded_df.to_csv(index=False), file_name="predicted_reviews.csv")

# Tab 3: View Sample Dataset
with tabs[2]:
    st.markdown("### Sample Dataset Used to Train Model")
    st.dataframe(df.style.highlight_max(axis=0))

