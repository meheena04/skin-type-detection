import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

# Set path to the main dataset folder
dataset_dir = "C:/sem5/DL PROJECT/Real-TIme-Skin-Type-Detection-main/skin-dataset"  # Change this to your dataset path

# Image dimensions (resize images for efficient processing)
img_height = 224
img_width = 224
batch_size = 32
validation_split = 0.2  # Use 20% of the data for validation

# Data preprocessing and augmentation for training data
train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,  # Rescale pixel values to [0, 1]
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=validation_split  # Split the data into train and validation
)

# Validation data should only be rescaled (no augmentation)
val_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=validation_split  # Split the data into train and validation
)

# Load training data (80% of the images)
train_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',  # Binary classification: dry or oily
    subset='training'  # Use the training subset (80%)
)

# Load validation data (20% of the images)
validation_generator = val_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    subset='validation'  # Use the validation subset (20%)
)

# Load pre-trained MobileNetV2 model without the top layer (for transfer learning)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Freeze the base model to retain pre-trained features
base_model.trainable = False

# Add custom classification layers
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),  # Dropout to reduce overfitting
    layers.Dense(1, activation='sigmoid')  # Sigmoid for binary classification
])

# Compile the model with a suitable optimizer and loss function
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train the model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator,
    verbose=2
)

# Save the trained model
model.save('skin_type_classification_model.h5')

# Evaluate the model on the validation data
val_loss, val_accuracy = model.evaluate(validation_generator)
print(f'Validation Loss: {val_loss}')
print(f'Validation Accuracy: {val_accuracy}')
