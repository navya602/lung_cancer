from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("model/model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect 15 input values
        features = [
            float(request.form[f"f{i}"]) for i in range(1, 16)
        ]

        final_features = np.array(features).reshape(1, -1)
        prediction = model.predict(final_features)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Value: {prediction[0]:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="⚠️ Please enter valid numeric values"
        )

if __name__ == "__main__":
    app.run(debug=True)
