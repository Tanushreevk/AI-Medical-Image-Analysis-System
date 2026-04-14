import numpy as np

def preprocess_data(data):
    X = []
    y = []

    for features, label in data:
        X.append(features)
        y.append(label)

    X = np.array(X) / 255.0
    y = np.array(y)

    print("✅ Preprocessing complete")
    return X, y