import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/medical_model.h5")

def predict_image(image_path):
    print(f"\n🔍 Predicting: {image_path}")

    # Read image
    img = cv2.imread(image_path)

    # Safety check
    if img is None:
        print("❌ Error: Image not found or wrong path")
        return

    # Resize and normalize
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.reshape(img, (1, 224, 224, 3))

    # Prediction (INSIDE function ✅)
    prediction = model.predict(img)[0][0]

    # Convert to percentage
    confidence = float(prediction)
    confidence = round(confidence * 100, 2)

    if prediction > 0.5:
        result = "PNEUMONIA"
    else:
        result = "NORMAL"
        confidence = 100 - confidence

    print(f"🧠 Prediction: {result} ({confidence}%)")

    return result