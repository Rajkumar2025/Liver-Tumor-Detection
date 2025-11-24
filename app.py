from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
import os
import cv2
import pickle

# Initialize Flask app
app = Flask(__name__)

# Load your trained model
MODEL_PATH = "TRAINING_EXPERIENCE.h5"
model = load_model(MODEL_PATH)

# Load class labels
with open("mlb.pickle", "rb") as f:
    mlb = pickle.load(f)

# Define upload folder
UPLOAD_FOLDER = "static/uploads"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Home Page Route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded!"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected!"})

    # Save uploaded image
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)

    # Process the image
    image = cv2.imread(file_path)
    image = cv2.resize(image, (96, 96))
    image = image.astype("float") / 255.0  # Normalize
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)

    # Get prediction
    proba = model.predict(image)[0]
    predicted_class = mlb.classes_[np.argmax(proba)]
    confidence = round(float(np.max(proba)) * 100, 2)

    return jsonify({
        "prediction": predicted_class,
        "confidence": confidence,
        "image_url": file_path
    })

# Run app on port 5002
if __name__ == "__main__":
    app.run(debug=True, port=5002)
