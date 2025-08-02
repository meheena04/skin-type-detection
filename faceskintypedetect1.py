import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

# Load the trained model (ensure this path is correct)
model = load_model("C:/sem5/DL PROJECT/Real-TIme-Skin-Type-Detection-main/skin_type_classifier.h5")

# Function to preprocess the image
def preprocess_image(img_path):
    image = cv2.imread(img_path)
    image = cv2.resize(image, (224, 224))  # Resize as per your model's requirement (224x224 from your training)
    image = image.astype('float32') / 255.0  # Normalize (if you didn't use MobileNet's preprocess_input)
    image = preprocess_input(image)  # Apply MobileNetV2 specific preprocessing
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Classify and display image
def classify_and_display(img_path):
    image = preprocess_image(img_path)
    prediction = model.predict(image)  # Model returns a probability
    predicted_class = (prediction > 0.5).astype("int32")  # Apply threshold to binary classification

    # Map predicted class to label
    class_labels = ['oily', 'dry']
    label = class_labels[predicted_class[0][0]]  # Accessing the first prediction

    # Read and display image with label
    original_image = cv2.imread(img_path)
    plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    plt.title(f'Prediction: {label}')
    plt.axis('off')
    plt.show()

# Example usage (Make sure to provide the correct image path)
classify_and_display("C:/sem5/DL PROJECT/Real-TIme-Skin-Type-Detection-main/skin-dataset/dry/kering (201).jpg")
