# Object Detection and Segmentation of Aceria guerreronis (Mandari) Disease

This project aims to detect and segment Aceria guerreronis (mandari) disease affecting coconuts in Kerala using advanced computer vision techniques.

## Table of Contents
- [Introduction](#introduction)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Deployment](#deployment)
- [Future Plans](#future-plans)
- [Contributing](#contributing)
- [License](#license)

## Introduction

The Aceria guerreronis (mandari) disease is a significant threat to coconut production in Kerala. This project leverages state-of-the-art object detection and image segmentation techniques to identify affected coconuts and highlight diseased areas.

## Features

- Object detection of coconuts using YOLOv5
- Image segmentation to identify diseased areas using U-Net or Mask R-CNN
- Data preprocessing including edge detection and histogram equalization
- Model training and evaluation pipeline
- Streamlit-based web application for easy interaction with the model

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/yourusername/aceria-guerreronis-detection.git
   cd aceria-guerreronis-detection
   ```

2. Set up a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Prepare your dataset

2. Train the object detection model:
   ```
   python train_yolo.py --img 640 --batch 16 --epochs 100 --data coco.yaml --weights yolov5s.pt
   ```

3. Train the segmentation model:
   ```
   python train_segmentation.py
   ```

4. Run inference on new images:
   ```
   python inference.py --input path/to/image.jpg --output path/to/output.jpg
   ```

## Deployment

This project uses Streamlit for deployment, providing an interactive web interface for the object detection and segmentation model.

To run the Streamlit app locally:

1. Navigate to the project directory.
2. Run the following command:
   ```
   streamlit run app.py
   ```
3. Open a web browser and go to `http://localhost:8501`.

For production deployment, consider using Streamlit Sharing or deploying to a cloud platform that supports Streamlit applications.

# coconut-vision-ai

## Project Pipeline 
![Workflow](Project_pipeline.png)



## YOLOv5s - Result
![Training Results](results/metrics/logs/weights/yolov5/runs/detect/train/results.png)


## YOLOV5 Test 
![Test Result](results/images/yolov5_test_result/test_yolov5.png)


## Segmentation (UNet) Results
![Mask Test Result](results/images/unet_test_results/unet_mask.jpeg)
![Test Result](results/images/unet_test_results/unet_segmentation.jpeg)


## Intergration Results 
![vision-ai](results/images/unet_test_results/intergration_yolo_unet.jpeg)


# Streamlit Deployment (Trail)
![vision-ai-streamlit](deployment/streamlit/images/1.png)
![vision-ai-streamlit](deployment/streamlit/images/2.png)


## Future Plans

We have exciting plans to further develop this application:

1. Mobile App Development: Create a mobile application using Flutter or React Native to allow farmers to capture and analyze images in the field.

2. Real-time Processing: Optimize the model for faster inference to support real-time analysis of video streams.

3. Expanded Disease Detection: Extend the model to detect and segment other common coconut diseases.

4. Integration with Agricultural Systems: Develop APIs to integrate our detection system with existing agricultural management software.

5. Localization: Add support for multiple languages to make the tool accessible to farmers across different regions.

6. Automated Reporting: Implement a feature to generate detailed reports on disease prevalence and severity based on analyzed images.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.






