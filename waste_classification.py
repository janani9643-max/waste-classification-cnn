"""
Waste Classification Using Convolutional Neural Network (CNN)
Deep Learning Mini Project (Ex.No 9) - MobileNetV2 Transfer Learning
Author: Janani D

Usage:
    python waste_classification.py                 # train, then choose an image in a dialog
    python waste_classification.py path/to/img.jpg # train, then predict the given image
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import image_dataset_from_directory

# ---------------- Configuration ----------------
# Dataset folder must contain one sub-folder per class:
# dataset/cardboard, dataset/glass, dataset/metal, dataset/paper, dataset/plastic, dataset/trash
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE_DIR, "dataset")
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42

if not os.path.exists(DATASET):
    print("Dataset path not found! Place the class folders inside the 'dataset' folder.")
    sys.exit()

# ---------------- Load data ----------------
train_ds = image_dataset_from_directory(
    DATASET, validation_split=0.2, subset="training",
    seed=SEED, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE)

val_ds = image_dataset_from_directory(
    DATASET, validation_split=0.2, subset="validation",
    seed=SEED, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)
print("Number of Classes:", num_classes)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ---------------- Build model ----------------
data_augmentation = Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                         include_top=False, weights="imagenet")
base_model.trainable = False

model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    data_augmentation,
    tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1),
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(num_classes, activation="softmax"),
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=3, restore_best_weights=True)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.3, patience=2, min_lr=0.00001)
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "best_waste_classification_cnn.keras", monitor="val_accuracy", save_best_only=True)

# ---------------- Train (stage 1) ----------------
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                    callbacks=[early_stopping, reduce_lr, checkpoint])

# ---------------- Fine-tune (stage 2) ----------------
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

fine_tune_history = model.fit(train_ds, validation_data=val_ds, epochs=5,
                              callbacks=[early_stopping, reduce_lr, checkpoint])

model.save("waste_classification_cnn.keras")

train_accuracy = fine_tune_history.history["accuracy"][-1]
val_accuracy = fine_tune_history.history["val_accuracy"][-1]
print()
print("Model saved successfully!")
print(f"Final Training Accuracy: {train_accuracy * 100:.2f} %")
print(f"Final Validation Accuracy: {val_accuracy * 100:.2f} %")

# ---------------- Graphs ----------------
accuracy_values = history.history["accuracy"] + fine_tune_history.history["accuracy"]
val_accuracy_values = history.history["val_accuracy"] + fine_tune_history.history["val_accuracy"]
loss_values = history.history["loss"] + fine_tune_history.history["loss"]
val_loss_values = history.history["val_loss"] + fine_tune_history.history["val_loss"]

plt.figure(figsize=(8, 5))
plt.plot(accuracy_values, label="Training Accuracy")
plt.plot(val_accuracy_values, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Waste Classification CNN Accuracy")
plt.legend()
plt.savefig("screenshots/accuracy_graph.png")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(loss_values, label="Training Loss")
plt.plot(val_loss_values, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Waste Classification CNN Loss")
plt.legend()
plt.savefig("screenshots/loss_graph.png")
plt.show()

# ---------------- Predict a new image ----------------
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    print()
    print("Select an image for prediction.")
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    image_path = filedialog.askopenfilename(
        title="Select Waste Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png"),
                   ("JPG Files", "*.jpg"),
                   ("PNG Files", "*.png")])
    root.destroy()

if not image_path:
    print("No image selected!")
    sys.exit()
if not os.path.exists(image_path):
    print("Image not found!")
    sys.exit()

img = image.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array, verbose=0)
predicted_index = np.argmax(prediction[0])
predicted_class = class_names[predicted_index]
confidence = prediction[0][predicted_index] * 100

print()
print("WASTE CLASSIFICATION")
print("Predicted Waste :", predicted_class)
print("Confidence :", f"{confidence:.2f} %")
print()
print("Class Probabilities:")
for i in range(num_classes):
    print(f"{class_names[i]} : {prediction[0][i] * 100:.2f}%")

plt.figure(figsize=(6, 6))
plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {predicted_class}\nConfidence: {confidence:.2f}%")
plt.savefig("screenshots/output.png")
plt.show()

print()
print("Program completed successfully!")
