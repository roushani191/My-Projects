
import os
from tensorflow.keras.models import load_model

print("Starting model test...")

model_path = os.path.join("model", "mobilenetv2.keras")

print("Model path:", os.path.abspath(model_path))
print("File exists:", os.path.exists(model_path))

if os.path.exists(model_path):
    print("Loading model...")
    model = load_model(model_path, compile=False)

    print("MODEL LOADED SUCCESSFULLY!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
else:
    print("ERROR: Model file not found!")

