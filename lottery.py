from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "I won the lottery",
    "This is a terrible day",
    "I am so happy with my winnings",
    "I lost all my money",
    "What a fantastic experience",
    "I am devastated by this loss",
    "The lottery changed my life",
    "I regret playing the lottery",
    "I would recommend playing the lottery",
    "I am broke after playing the lottery"
    ]
labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)
def predict_sentiment(text):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)
    return "Positive" if prediction[0] == 1 else "Negative"
if __name__ == "__main__":
    user_input = input("Enter a lottery experience: ")
    sentiment = predict_sentiment(user_input)
    print(f"The sentiment of the experience is: {sentiment}")
    