import os
import cv2
import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from ultralytics import YOLO
from pathlib import Path

# YOLOv5
# Load the results.csv file
results_file = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/logs/runs/detect/train/results.csv"
results = pd.read_csv(results_file)

# Display the first few rows of the results to understand its structure
print(results.head())

# Define the path to results.png and confusion_matrix.png
results_img_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/logs/runs/detect/train/results.png"
confusion_matrix_img_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/logs/runs/detect/train/confusion_matrix.png"

# Load and display the training results image
results_img = mpimg.imread(results_img_path)
plt.figure(figsize=(10, 8))
plt.imshow(results_img)
plt.axis("off")
plt.title("Training Results")
plt.show()

# Load and display the confusion matrix image
confusion_matrix_img = mpimg.imread(confusion_matrix_img_path)
plt.figure(figsize=(10, 8))
plt.imshow(confusion_matrix_img)
plt.axis("off")
plt.title("Confusion Matrix")
plt.show()

# Define the path to the trained model
# model_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/src/runs/detect/train/weights/best.pt"
model_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/metics/logs/weights/yolov5/runs/detect/train/weights/best.pt"

# Load the YOLO model
model = YOLO(model_path)


# Function to perform inference on a single image
def perform_inference(image_path):
    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    # Perform inference
    results = model(image)

    # Debug: Print the results object to understand its structure
    print(results)

    # Extract predictions
    predictions = results[0].boxes

    # Display the image with bounding boxes
    for box in predictions:
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )  # Extract bounding box coordinates
        conf = box.conf[0].item()  # Extract confidence
        cls = int(box.cls[0])  # Extract class
        label = f"{model.names[cls]} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
        )

    # Show the image
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Inference Result")
    plt.show()


# Perform inference on a test image
test_image_path = "/Users/akb/Downloads/1*KrI2GTqx2X2ojBB9EQUxcg.jpg"
perform_inference(test_image_path)


# Batch inference: Perform inference on a directory of images
def perform_batch_inference(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for file_name in os.listdir(input_dir):
        if file_name.endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(input_dir, file_name)
            output_path = os.path.join(output_dir, file_name)

            # Load and process the image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Could not read image: {image_path}")
                continue

            # Perform inference
            results = model(image)
            predictions = results[0].boxes  # Bounding box predictions

            # Draw bounding boxes
            for box in predictions:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = box.conf[0].item()
                cls = int(box.cls[0])
                label = f"{model.names[cls]} {conf:.2f}"
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

            # Save the output image
            cv2.imwrite(output_path, image)
            print(f"Processed and saved: {output_path}")


# Perform batch inference on a directory of images
input_directory = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/images/test"
output_directory = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/images/yolov5_test_result"
perform_batch_inference(input_directory, output_directory)


# UNet

# Set the framework to tf.keras
import os

os.environ["SM_FRAMEWORK"] = "tf.keras"

import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from pycocotools.coco import COCO
from PIL import Image
import os


# Define custom objects
def binary_crossentropy_plus_jaccard_loss(y_true, y_pred):
    bce = tf.keras.losses.BinaryCrossentropy()(y_true, y_pred)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    jaccard = intersection / (union + tf.keras.backend.epsilon())
    return bce - tf.math.log(jaccard + tf.keras.backend.epsilon())


def iou_score(y_true, y_pred):
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    iou = intersection / (union + tf.keras.backend.epsilon())
    return iou


# Paths
model_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/metics/logs/weights/unet_model/unet_model_100epoch.h5"
test_images_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/test/images"
annotations_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/test/_annotations.coco.json"

# Load the trained U-Net model with TensorFlow/Keras
unet_model = tf.keras.models.load_model(
    model_path,
    custom_objects={
        "binary_crossentropy_plus_jaccard_loss": binary_crossentropy_plus_jaccard_loss,
        "iou_score": iou_score,
    },
)


class COCODataset(tf.keras.utils.Sequence):
    def __init__(self, root, annFile, transform=None):
        self.root = root
        self.coco = COCO(annFile)
        self.transform = transform
        self.ids = list(sorted(self.coco.imgs.keys()))

    def __getitem__(self, index):
        img_id = self.ids[index]
        path = self.coco.loadImgs(img_id)[0]["file_name"]

        # Load image
        image = Image.open(os.path.join(self.root, path)).convert("RGB")

        # Load mask
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        mask = np.zeros((640, 640))  # Assuming original size is 640x640
        for ann in anns:
            mask = np.maximum(self.coco.annToMask(ann), mask)

        # Resize mask to match model input size
        mask = Image.fromarray(mask)
        mask = mask.resize((256, 256), Image.NEAREST)  # Use nearest neighbor for masks
        mask = np.array(mask)

        # Apply transformations
        if self.transform:
            image = self.transform(image)
        mask = tf.convert_to_tensor(mask, dtype=tf.float32)[
            tf.newaxis
        ]  # Add channel dimension

        return image, mask

    def __len__(self):
        return len(self.ids)


def preprocess_image(image):
    image = np.array(image)
    image = tf.image.resize(image, [256, 256])  # Resize to match model input shape
    image = image / 255.0
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image


# DataLoader for the test set
test_dataset = COCODataset(
    root=test_images_path, annFile=annotations_path, transform=preprocess_image
)


def evaluate_model(model, dataloader):
    all_preds = []
    all_labels = []

    for images, labels in dataloader:
        images = tf.image.resize(images, [256, 256])  # Resize to model input shape
        predictions = model.predict(images)
        predictions = predictions.squeeze()  # Remove channel dimension if necessary
        predictions = predictions > 0.5  # Thresholding the predictions

        all_preds.append(predictions)
        all_labels.append(labels)

    # Convert lists to numpy arrays and flatten
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Debugging shapes
    print(f"Predictions shape: {all_preds.shape}")
    print(f"Labels shape: {all_labels.shape}")

    all_preds_flat = all_preds.flatten()
    all_labels_flat = all_labels.flatten()

    return all_preds_flat, all_labels_flat


# Metric functions
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def calculate_metrics(predictions, labels):
    predictions = (predictions > 0.5).astype(int)  # Ensure binary predictions
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="binary")
    recall = recall_score(labels, predictions, average="binary")
    f1 = f1_score(labels, predictions, average="binary")
    return accuracy, precision, recall, f1


def calculate_iou(predictions, labels):
    intersection = np.logical_and(labels, predictions)
    union = np.logical_or(labels, predictions)
    iou = np.sum(intersection) / np.sum(union)
    return iou


# Run evaluation
preds, labels = evaluate_model(unet_model, test_dataset)

# Calculate metrics
accuracy, precision, recall, f1 = calculate_metrics(preds, labels)
iou = calculate_iou(preds, labels)

# Print metrics
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"IoU: {iou:.4f}")


# Plotting
import matplotlib.pyplot as plt
import seaborn as sns


def plot_loss(history):
    plt.figure(figsize=(12, 6))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


def plot_metrics(accuracy, precision, recall, f1):
    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
    }
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(metrics.keys()), y=list(metrics.values()))
    plt.title("Evaluation Metrics")
    plt.ylabel("Score")
    plt.show()


def plot_predictions(images, predictions, labels, num_samples=5):
    plt.figure(figsize=(15, 10))
    for i in range(num_samples):
        plt.subplot(num_samples, 3, 3 * i + 1)
        plt.imshow(images[i].squeeze(), cmap="gray")
        plt.title("Image")
        plt.axis("off")

        plt.subplot(num_samples, 3, 3 * i + 2)
        plt.imshow(predictions[i].squeeze(), cmap="gray")
        plt.title("Prediction")
        plt.axis("off")

        plt.subplot(num_samples, 3, 3 * i + 3)
        plt.imshow(labels[i].squeeze(), cmap="gray")
        plt.title("Ground Truth")
        plt.axis("off")

    plt.show()


def plot_iou_curve(preds, labels):
    thresholds = np.linspace(0.1, 0.9, 9)
    iou_scores = []

    for threshold in thresholds:
        bin_preds = preds > threshold
        iou = calculate_iou(bin_preds, labels)
        iou_scores.append(iou)

    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, iou_scores, marker="o")
    plt.title("IoU vs. Threshold")
    plt.xlabel("Threshold")
    plt.ylabel("IoU")
    plt.grid(True)
    plt.show()


# Plot metrics
plot_metrics(accuracy, precision, recall, f1)

# Plot IoU curve
plot_iou_curve(preds, labels)

# Visualize some predictions
images, labels = next(iter(test_dataset))
predictions = unet_model.predict(images)
predictions = predictions > 0.5
plot_predictions(images, predictions, labels)
