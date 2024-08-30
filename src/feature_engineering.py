# Augmentation
import cv2
import numpy as np
import albumentations as A
import os


# Define the augmentation pipeline
def get_train_transforms():
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5
            ),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.5),
            A.RandomResizedCrop(
                height=512, width=512, scale=(0.8, 1.0), ratio=(0.75, 1.33), p=0.5
            ),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["labels"]),
    )


# Normalize bounding boxes
def normalize_bbox(bbox, width, height):
    x_center, y_center, box_width, box_height = bbox
    x_center /= width
    y_center /= height
    box_width /= width
    box_height /= height
    return [x_center, y_center, box_width, box_height]


# Load images and labels
def load_image_and_labels(image_path, label_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width, _ = image.shape

    boxes = []
    labels = []
    with open(label_path, "r") as f:
        for line in f.readlines():
            label, x_center, y_center, box_width, box_height = map(
                float, line.strip().split()
            )
            bbox = normalize_bbox(
                [x_center, y_center, box_width, box_height], width, height
            )
            boxes.append(bbox)
            labels.append(int(label))

    return image, boxes, labels


# Save augmented images and labels
def save_augmented_image_and_labels(
    image, boxes, labels, image_save_path, label_save_path
):
    cv2.imwrite(image_save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    with open(label_save_path, "w") as f:
        for box, label in zip(boxes, labels):
            x_center, y_center, box_width, box_height = box
            f.write(f"{label} {x_center} {y_center} {box_width} {box_height}\n")


# Check bounding boxes for validity
def check_bboxes(bboxes):
    for bbox in bboxes:
        for coord in bbox:
            if coord <= 0 or coord > 1:
                return False
    return True


# Augment dataset
def augment_dataset(
    image_dir, label_dir, output_image_dir, output_label_dir, num_augments=9
):
    transform = get_train_transforms()

    if not os.path.exists(output_image_dir):
        os.makedirs(output_image_dir)
    if not os.path.exists(output_label_dir):
        os.makedirs(output_label_dir)

    image_files = [f for f in os.listdir(image_dir) if f.endswith(".jpg")]
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        label_path = os.path.join(label_dir, image_file.replace(".jpg", ".txt"))

        image, boxes, labels = load_image_and_labels(image_path, label_path)

        # Debugging: Print bounding boxes before augmentation
        print(f"Original boxes for {image_file}: {boxes}")

        # Validate bounding boxes
        if not check_bboxes(boxes):
            print(f"Invalid bounding boxes for {image_file}: {boxes}")
            continue

        for i in range(num_augments):
            augmented = transform(image=image, bboxes=boxes, labels=labels)
            aug_image = augmented["image"]
            aug_boxes = augmented["bboxes"]
            aug_labels = augmented["labels"]

            # Skip saving if no bounding boxes are present
            if not aug_boxes:
                print(
                    f"Skipping augmentation {i} for {image_file} due to empty bounding boxes."
                )
                continue

            # Ensure the numpy array has positive strides
            aug_image = np.ascontiguousarray(aug_image)

            # Debugging: Print bounding boxes after augmentation
            print(f"Augmented boxes for {image_file} (augmentation {i}): {aug_boxes}")

            aug_image_save_path = os.path.join(
                output_image_dir, f"{os.path.splitext(image_file)[0]}_aug_{i}.jpg"
            )
            aug_label_save_path = os.path.join(
                output_label_dir, f"{os.path.splitext(image_file)[0]}_aug_{i}.txt"
            )

            save_augmented_image_and_labels(
                aug_image,
                aug_boxes,
                aug_labels,
                aug_image_save_path,
                aug_label_save_path,
            )

            print(f"Augmented image saved to: {aug_image_save_path}")
            print(f"Augmented label saved to: {aug_label_save_path}")


# Specify directories and run augmentation
image_dir = "/Users/akb/Desktop/Capstone_project/data/Preprocessed_data/rescaled"
label_dir = "/Users/akb/Desktop/Capstone_project/data/annotated"
output_image_dir = "/Users/akb/Desktop/Capstone_project/data/agumented/images"
output_label_dir = "/Users/akb/Desktop/Capstone_project/data/agumented/labels"

augment_dataset(
    image_dir, label_dir, output_image_dir, output_label_dir, num_augments=9
)
