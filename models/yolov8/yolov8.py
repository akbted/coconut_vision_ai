# Import Libraries
import os
import yaml
from pathlib import Path
from ultralytics import YOLO  # Ensure you have ultralytics library installed


# Load Configuration
def load_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config


# Dataset Configuration for YOLOv8
def prepare_dataset(config):
    dataset_dir = config["dataset_dir"]
    train_dir = config["train_dir"]
    val_dir = config["val_dir"]
    nc = config["nc"]
    names = config["names"]

    data_yaml = {
        "path": dataset_dir,
        "train": train_dir,
        "val": val_dir,
        "nc": nc,
        "names": names,
    }

    with open(os.path.join(dataset_dir, "data.yaml"), "w") as file:
        yaml.dump(data_yaml, file, default_flow_style=False)

    print(
        f"Dataset configuration file saved to: {os.path.join(dataset_dir, 'data.yaml')}"
    )


# Train the YOLOv8 Model
def train_yolov8(config):
    dataset_dir = config["dataset_dir"]
    weights = config["weights"]
    epochs = config["epochs"]
    batch = config["batch"]
    imgsz = config["imgsz"]

    # Custom directories for saving results
    project_dir = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/logs/yolov8"  # Path to the directory where results will be saved
    experiment_name = "yolov8_coconut_detection_experiment"  # Name of the experiment (used as the folder name)

    # Early Stopping Configuration
    patience = 10  # Number of epochs with no improvement to wait before stopping

    model = YOLO(weights)  # Load the YOLOv8 model with pre-trained weights

    model.train(
        data=os.path.join(dataset_dir, "data.yaml"),  # Path to data config file
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=project_dir,  # Custom directory to save results and logs
        name=experiment_name,  # Name of the experiment (used as the folder name within project_dir)
    )

    print(
        f"Training completed. The results are saved in: {os.path.join(project_dir, experiment_name)}"
    )


# Main Function
def main():
    config_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/config/yolov8_config.yaml"  # Path to the configuration file
    config = load_config(config_path)  # Load the configuration

    prepare_dataset(config)  # Prepare the dataset
    train_yolov8(config)  # Train the YOLOv8 model


if __name__ == "__main__":
    main()
