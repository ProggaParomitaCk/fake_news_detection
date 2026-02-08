from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["news"]
    
    # Convert text → vector
    transformed_text = tfidf.transform([text])
    
    # Prediction
    result = model.predict(transformed_text)[0]

    if result == 1:
        output = "Fake News ❌"
    else:
        output = "Real News ✅"

    return render_template("index.html", prediction=output)

if __name__ == "__main__":
    app.run(debug=True)