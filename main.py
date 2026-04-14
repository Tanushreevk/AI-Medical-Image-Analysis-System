from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.model import build_model
from sklearn.model_selection import train_test_split

# 🔥 Step 1: Load Data
data_path = "data/chest_xray/train"
data = load_data(data_path)

# 🔥 Step 2: Preprocess
X, y = preprocess_data(data)

print("\n📊 Dataset Info:")
print("X shape:", X.shape)
print("y shape:", y.shape)

# 🔥 Step 3: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("✅ Data split done")

# 🔥 Step 4: Build Model
model = build_model()

# 🔥 Step 5: Train Model
print("🚀 Training started...")

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=3,
    batch_size=32
)

print("✅ Training complete")
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# 🔥 Predictions
y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)

print("\n📊 Evaluation Results:")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
model.save("models/medical_model.h5")
print("✅ Model saved successfully")
from src.predict import predict_image

import os
from src.predict import predict_image

print("\n🔍 Running prediction test...")

test_dir = "data/chest_xray/train/NORMAL"

# Automatically pick one image
test_image = os.path.join(test_dir, os.listdir(test_dir)[0])

predict_image(test_image)
from src.visualize import plot_training

# Plot graphs
plot_training(history)