import os
import cv2

def load_data(data_dir, img_size=224):
    categories = ["NORMAL", "PNEUMONIA"]
    data = []

    for category in categories:
        path = os.path.join(data_dir, category)
        label = categories.index(category)

        print(f"\n📂 Loading {category} images...")

        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                image = cv2.imread(img_path)

                if image is None:
                    continue

                image = cv2.resize(image, (img_size, img_size))
                data.append([image, label])

            except Exception as e:
                print(f"Error: {e}")

    print("\n✅ Data loading complete")
    return data