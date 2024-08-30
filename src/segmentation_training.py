# Set the framework to tf.keras
import os

os.environ["SM_FRAMEWORK"] = "tf.keras"

import yaml
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import Sequence
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from segmentation_models import Unet, get_preprocessing
from segmentation_models.losses import bce_jaccard_loss
from segmentation_models.metrics import iou_score


# Define the path to the YAML configuration file
config_path = (
    "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/config/unet_config.yaml"
)

# Load the config file
with open(config_path, "r") as file:
    config = yaml.safe_load(file)


# Custom Dataset Loader
class CustomDataset(Sequence):
    def __init__(self, images_dir, masks_dir, input_shape=(256, 256), batch_size=6):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.image_ids = os.listdir(images_dir)
        self.on_epoch_end()

    def __len__(self):
        return len(self.image_ids) // self.batch_size

    def __getitem__(self, index):
        batch_image_ids = self.image_ids[
            index * self.batch_size : (index + 1) * self.batch_size
        ]
        images, masks = self.__data_generation(batch_image_ids)
        return images, masks

    def on_epoch_end(self):
        np.random.shuffle(self.image_ids)

    def __data_generation(self, batch_image_ids):
        images = []
        masks = []

        for image_id in batch_image_ids:
            image_path = os.path.join(self.images_dir, image_id)
            mask_path = os.path.join(
                self.masks_dir, os.path.splitext(image_id)[0] + ".png"
            )

            image = load_img(image_path, target_size=self.input_shape)
            image = img_to_array(image)
            image = image / 255.0  # Normalize the image

            mask = load_img(
                mask_path, target_size=self.input_shape, color_mode="grayscale"
            )
            mask = img_to_array(mask)
            mask = mask / 255.0  # Normalize the mask
            mask = (mask > 0.5).astype(np.float32)  # Binarize and convert to float32

            images.append(image)
            masks.append(mask)

        return np.array(images), np.array(masks)


# Load dataset paths and parameters from config
train_images_dir = config["data"]["train_images_dir"]
train_masks_dir = config["data"]["train_masks_dir"]
val_images_dir = config["data"]["val_images_dir"]
val_masks_dir = config["data"]["val_masks_dir"]
input_shape = tuple(config["data"]["input_shape"])
batch_size = config["data"]["batch_size"]

# Create dataset objects
train_dataset = CustomDataset(
    train_images_dir, train_masks_dir, input_shape=input_shape, batch_size=batch_size
)
val_dataset = CustomDataset(
    val_images_dir, val_masks_dir, input_shape=input_shape, batch_size=batch_size
)

# Define the backbone and preprocess input
BACKBONE = config["model"]["backbone"]
preprocess_input = get_preprocessing(BACKBONE)

# Define the U-Net model with transfer learning
model = Unet(
    backbone_name=BACKBONE,
    encoder_weights=config["model"]["encoder_weights"],
    input_shape=tuple(config["model"]["input_shape"]),
    classes=config["model"]["classes"],
    activation=config["model"]["activation"],
)

# Compile the model
model.compile(
    optimizer=config["training"]["optimizer"],
    loss=bce_jaccard_loss,
    metrics=config["training"]["metrics"],
)

# Train the model
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=config["training"]["epochs"],
    verbose=1,
)

# Save the model
save_dir = config["save"]["directory"]
os.makedirs(save_dir, exist_ok=True)
model_save_path = os.path.join(save_dir, config["save"]["model_name"])
model.save(model_save_path)
print("Training complete and model saved at", model_save_path)
