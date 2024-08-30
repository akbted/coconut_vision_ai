# Import Libraries
import os
import yaml
from pathlib import Path
from ultralytics import YOLO


# Load Configuration
def load_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config


# Dataset Configuration for YOLOV5
def prepare_dataset(config):
    dataset_dir = config["dataset_dir"]
    train_dir = config["train_dir"]
    val_dir = config["val_dir"]
    nc = config["nc"]
    names = config["names"]

    data_yaml = {"train": train_dir, "val": val_dir, "nc": nc, "names": names}

    with open(os.path.join(dataset_dir, "data.yaml"), "w") as file:
        yaml.dump(data_yaml, file, default_flow_style=False)

    print(
        f"Dataset configuration file saved to: {os.path.join(dataset_dir, 'data.yaml')}"
    )


# Train the YOLOv5 Model
def train_yolov5(config):
    dataset_dir = config["dataset_dir"]
    weights = config["weights"]
    epochs = config["epochs"]
    batch = config["batch"]
    img_size = config["img_size"]

    model = YOLO(weights)  # Load the YOLOv5 model with pre-trained weights

    model.train(
        data=os.path.join(dataset_dir, "data.yaml"),  # Path to data config file
        epochs=epochs,
        batch=batch,
        imgsz=img_size,
    )

    print(f"Training completed with weights saved to: {weights}")


# Main Function
def main():
    config_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/config/yolo_config.yaml"  # Path to the configuration file
    config = load_config(config_path)  # Load the configuration

    prepare_dataset(config)  # Prepare the dataset
    train_yolov5(config)  # Train the YOLOv5 model


if __name__ == "__main__":
    main()


"""
Things to do: 
Adding Custom Paths for YOLOv5 Training and storing the result in results, metrics, logs etc
"""
