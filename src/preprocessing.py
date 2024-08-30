# Preprocessing

# Split Data into Train, Validation, and Test Sets
import os
import shutil
from sklearn.model_selection import train_test_split

# Paths
image_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/Preprocessed_data/rescaled_increased_quality"
label_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/annotated"
train_image_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/images/train"
val_image_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/images/val"
test_image_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/images/test"
train_label_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/labels/train"
val_label_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/labels/val"
test_label_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_for_training/labels/test"

# Create directories if they don't exist
os.makedirs(train_image_dir, exist_ok=True)
os.makedirs(val_image_dir, exist_ok=True)
os.makedirs(test_image_dir, exist_ok=True)
os.makedirs(train_label_dir, exist_ok=True)
os.makedirs(val_label_dir, exist_ok=True)
os.makedirs(test_label_dir, exist_ok=True)

# Get all image files
images = [f for f in os.listdir(image_dir) if f.endswith((".jpg", ".jpeg", ".png"))]

# Split data
train_images, test_images = train_test_split(images, test_size=0.2, random_state=42)
train_images, val_images = train_test_split(
    train_images, test_size=0.2, random_state=42
)


def move_files(file_list, src_image_dir, src_label_dir, dest_image_dir, dest_label_dir):
    for file in file_list:
        base_name = os.path.splitext(file)[0]
        image_path = os.path.join(src_image_dir, file)
        label_path = os.path.join(src_label_dir, base_name + ".txt")

        if os.path.exists(image_path) and os.path.exists(label_path):
            shutil.copy(image_path, dest_image_dir)
            shutil.copy(label_path, dest_label_dir)


# Move files
move_files(train_images, image_dir, label_dir, train_image_dir, train_label_dir)
move_files(val_images, image_dir, label_dir, val_image_dir, val_label_dir)
move_files(test_images, image_dir, label_dir, test_image_dir, test_label_dir)

print("Train,Val,Test Split - completed")


# Function to crop out the object (For segementation model)
import os
import cv2
from pathlib import Path
from PIL import Image, ImageEnhance
import numpy as np
import torch
from ultralytics import YOLO
import pandas as pd

# Define the path to the trained model
model_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/metics/logs/weights/yolov5/runs/detect/train/weights/best.pt"

# Load the YOLO model
model = YOLO(model_path)

# Define directories
input_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/raw"
output_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/Preprocessed_data/segmentation/cropped"

# Ensure output directory exists
Path(output_dir).mkdir(parents=True, exist_ok=True)


def enhance_image(image):
    """Enhance contrast and sharpness of the image."""
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.5)
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(2.0)
    return image


def process_image(image_path, output_path, new_size=(512, 512)):
    """Process an image: crop, resize, enhance, and save cropped objects."""
    # Load image using OpenCV
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    # Perform inference
    results = model(image)
    predictions = results[0].boxes  # Bounding box predictions

    # Process each detected object
    for i, box in enumerate(predictions):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = box.conf[0].item()
        cls = int(box.cls[0])
        label = f"{model.names[cls]} {conf:.2f}"

        # Crop the detected object
        cropped_img = image[y1:y2, x1:x2]

        # Convert cropped image to PIL for resizing and enhancement
        cropped_pil = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))

        # Resize (enlarge) the cropped image
        enlarged_img = cropped_pil.resize(new_size, Image.Resampling.BILINEAR)

        # Enhance the resized image
        enhanced_img = enhance_image(enlarged_img)

        # Save the processed image
        output_file = Path(output_path) / f"{Path(image_path).stem}_object_{i}.png"
        enhanced_img.save(output_file)
        print(f"Saved processed image to: {output_file}")


def perform_batch_inference(input_dir, output_dir):
    """Perform batch inference on a directory of images."""
    for file_name in os.listdir(input_dir):
        if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(input_dir, file_name)
            process_image(image_path, output_dir)


# Process all images from the raw directory
perform_batch_inference(input_dir, output_dir)


# Segmentation
# Function to annotate the Mask

import os
import json
import numpy as np
import cv2
from pycocotools.coco import COCO
import matplotlib.pyplot as plt


def coco_to_masks(annotations_file, images_dir, masks_dir):
    os.makedirs(masks_dir, exist_ok=True)
    coco = COCO(annotations_file)
    image_ids = coco.getImgIds()

    for image_id in image_ids:
        image_info = coco.loadImgs(image_id)[0]
        image_path = os.path.join(images_dir, image_info["file_name"])
        image = cv2.imread(image_path)
        height, width = image.shape[:2]

        mask = np.zeros((height, width), dtype=np.uint8)

        annotation_ids = coco.getAnnIds(imgIds=image_info["id"])
        annotations = coco.loadAnns(annotation_ids)

        for annotation in annotations:
            polygon = np.array(annotation["segmentation"][0]).reshape(-1, 2)
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)

        mask_filename = os.path.splitext(image_info["file_name"])[0] + ".png"
        mask_path = os.path.join(masks_dir, mask_filename)
        cv2.imwrite(mask_path, mask)


# Function to visualise the mask


def visualize_masks(images_dir, masks_dir, num_samples=5):
    image_files = os.listdir(images_dir)
    mask_files = os.listdir(masks_dir)
    available_samples = min(len(image_files), num_samples)
    samples = np.random.choice(image_files, available_samples, replace=False)

    for sample in samples:
        image_path = os.path.join(images_dir, sample)
        mask_path = os.path.join(masks_dir, os.path.splitext(sample)[0] + ".png")

        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            continue

        mask_colored = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.7, mask_colored, 0.3, 0)

        plt.figure(figsize=(10, 5))
        plt.subplot(1, 3, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(mask, cmap="gray")
        plt.title("Mask")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        plt.title("Overlay")
        plt.axis("off")

        plt.show()


# Driver Functions

train_images_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/train/images"
train_annotations_file = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/train/_annotations.coco.json"
train_masks_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/train/masks"

val_images_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/valid/images"
val_annotations_file = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/valid/_annotations.coco.json"
val_masks_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/valid/masks"

test_images_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/test/images"
test_annotations_file = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/test/_annotations.coco.json"
test_masks_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/ready_to_train_unet/test/masks"

# Convert annotations to masks
coco_to_masks(train_annotations_file, train_images_dir, train_masks_dir)
coco_to_masks(val_annotations_file, val_images_dir, val_masks_dir)
coco_to_masks(test_annotations_file, test_images_dir, test_masks_dir)

# Visualize masks
visualize_masks(train_images_dir, train_masks_dir, num_samples=3)
visualize_masks(val_images_dir, val_masks_dir, num_samples=3)
visualize_masks(test_images_dir, test_masks_dir, num_samples=3)
