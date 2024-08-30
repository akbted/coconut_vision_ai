import torch
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import tensorflow as tf

# Load YOLOv5 model
yolo_model = torch.hub.load(
    "ultralytics/yolov5",
    "custom",
    path="/Users/akb/Desktop/Capstone_project/models/yolov5/runs/train/exp14/weights/best.pt",
)

# Load U-Net model
unet_model_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/metics/logs/weights/unet_model/unet_model_100epoch.h5"
unet_model = tf.keras.models.load_model(
    unet_model_path,
    custom_objects={"binary_crossentropy_plus_jaccard_loss": None, "iou_score": None},
)


def enhance_image(image):
    # Convert OpenCV image (BGR) to PIL image (RGB)
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(pil_image)
    image = enhancer.enhance(1.5)

    # Enhance sharpness
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(2.0)

    # Convert PIL image back to OpenCV format
    enhanced_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return enhanced_image


def segment_coconut(coconut_image, target_size=(256, 256)):
    # Preprocess coconut image for U-Net
    if coconut_image.size == 0:  # Check if the image is empty
        return np.zeros((target_size[1], target_size[0]), dtype=np.uint8)

    coconut_image = cv2.resize(
        coconut_image, target_size
    )  # Resize as required by U-Net
    coconut_image = coconut_image / 255.0  # Normalize
    coconut_image = np.expand_dims(coconut_image, axis=0)  # Add batch dimension

    # Predict segmentation mask
    mask = unet_model.predict(coconut_image)[0]
    mask = (mask > 0.5).astype(np.uint8)  # Threshold mask
    return mask


def process_image(image_path):
    # Load the image
    frame = cv2.imread(image_path)

    # Convert OpenCV image (BGR) to PIL image (RGB)
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Perform inference with YOLO model
    results = yolo_model(pil_image)

    # Get bounding boxes
    boxes = results.xyxy[0].numpy()

    for i, box in enumerate(boxes):
        # Extract coordinates
        x1, y1, x2, y2 = map(int, box[:4])

        # Crop image
        coconut_crop = frame[y1:y2, x1:x2]

        # Ensure coconut_crop is valid
        if coconut_crop.size == 0:
            continue

        # Segment the coconut
        mask = segment_coconut(coconut_crop)

        # Resize the mask to match the original detected region
        mask_resized = cv2.resize(
            mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR
        )

        # Create a color mask
        color_mask = np.zeros_like(frame[y1:y2, x1:x2])
        color_mask[mask_resized == 1] = [0, 0, 255]  # Red color for diseased area

        # Overlay the mask on the cropped region
        frame[y1:y2, x1:x2] = cv2.addWeighted(
            frame[y1:y2, x1:x2], 0.7, color_mask, 0.3, 0
        )

        # Draw rectangle around the detected object
        cv2.rectangle(
            frame, (x1, y1), (x2, y2), (255, 0, 0), 2
        )  # Blue color in BGR format

    return frame


def main():
    # Path to your test image
    image_path = "/Users/akb/Downloads/96da2f590cd7246bbde0051047b0d6f7_MANDARI_1.jpg"  # Replace with your image path

    # Process the image
    processed_frame = process_image(image_path)

    # Display the resulting image
    cv2.imshow("Detection and Segmentation Result", processed_frame)
    cv2.waitKey(0)  # Wait for a key press to close the image window

    # Close all windows
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
