import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# User input
email = input("Enter email text: ")

# Convert text
email_vector = vectorizer.transform([email])

# Predict
prediction = model.predict(email_vector)

if prediction[0] == 1:
    print("Phishing Email")
else:
    print("Safe Email")