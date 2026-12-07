import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)
@app.route("/")
def home():
    return render_template("index.html")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "mobilenetv2.keras"
)
print("Loading MobileNetV2 model...")

model = load_model(MODEL_PATH, compile=False)

print("Model loaded successfully!")

# Six waste classification categories
CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

print("Waste categories loaded:", CLASS_NAMES)
@app.route("/predict", methods=["POST"])

def predict():

    try:
        # Check uploaded image
        if "image" not in request.files:
            return jsonify({"error": "No image was uploaded."}), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"error": "Please select an image."}), 400

        # Read and preprocess image
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        # IMPORTANT:
        # Your trained model already contains a Rescaling layer.
        # Do not divide the image by 255 here.

        # Predict
        predictions = model.predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_index])

        category = CLASS_NAMES[predicted_index]

        # Disposal recommendations
        disposal_guide = {
            "cardboard": {
                "bin": "Blue Recycling Bin",
                "description": "Keep cardboard clean and dry before recycling."
            },
            "glass": {
                "bin": "Glass Recycling Bin",
                "description": "Separate glass bottles and jars for recycling."
            },
            "metal": {
                "bin": "Metal Recycling Bin",
                "description": "Clean metal cans and containers before recycling."
            },
            "paper": {
                "bin": "Paper Recycling Bin",
                "description": "Keep paper dry and separate from other waste."
            },
            "plastic": {
                "bin": "Plastic Recycling Bin",
                "description": "Clean plastic containers before recycling."
            },
            "trash": {
                "bin": "General Waste Bin",
                "description": "Dispose of non-recyclable waste appropriately."
            }
        }

        recommendation = disposal_guide[category]

        # Return JSON response
        return jsonify({
            "success": True,
            "category": category,
            "confidence": confidence,
            "bin": recommendation["bin"],
            "description": recommendation["description"]
        })

    except Exception as e:
        print("Prediction error:", str(e))

        return jsonify({
            "error": str(e)
        }), 500


print("Loading MobileNetV2 model...")

model = load_model(MODEL_PATH, compile=False)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
if __name__ == "__main__":
    app.run(debug=True)
    