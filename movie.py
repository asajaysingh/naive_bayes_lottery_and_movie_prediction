from sklearn.feature_extraction.text import  CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "I love this movie",
    "This film is terrible",
    "I enjoyed the plot",
    "The acting was bad",
    "What a fantastic experience",
    "I hated the ending",
    "The cinematography was stunning",
    "The storyline was boring",
    "I would recommend this movie",
    "I regret watching this film"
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
    user_input = input("Enter a movie review: ")
    sentiment = predict_sentiment(user_input)
    print(f"The sentiment of the review is: {sentiment}")


