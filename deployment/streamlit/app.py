# General libraries
import os
from pathlib import Path

os.environ["SM_FRAMEWORK"] = "tf.keras"

# Numerical and image processing libraries
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance

# Machine learning and deep learning libraries
import torch
import tensorflow as tf
from tensorflow.keras.utils import Sequence
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from segmentation_models import Unet, get_preprocessing
from segmentation_models.losses import bce_jaccard_loss
from segmentation_models.metrics import iou_score

# Streamlit for web application
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# YOLO specific import
from ultralytics import YOLO

# Load YOLOv5 model
yolo_model = torch.hub.load(
    "ultralytics/yolov5",
    "custom",
    path="/Users/akb/Desktop/Capstone_project/models/yolov5/runs/train/exp14/weights/best.pt",
)

# Load U-Net model
unet_model_path = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/results/metrics/logs/weights/unet_model/unet_model_100epoch.h5"
unet_model = tf.keras.models.load_model(
    unet_model_path,
    custom_objects={
        "binary_crossentropy_plus_jaccard_loss": bce_jaccard_loss,
        "iou_score": iou_score,
    },
)


def enhance_image(image):
    try:
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        enhancer = ImageEnhance.Contrast(pil_image)
        image = enhancer.enhance(1.5)
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)
        enhanced_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        return enhanced_image
    except Exception as e:
        st.error(f"Error enhancing image: {e}")
        return image


def segment_coconut(coconut_image, target_size=(256, 256)):
    try:
        if coconut_image.size == 0:
            return np.zeros((target_size[1], target_size[0]), dtype=np.uint8)
        coconut_image = cv2.resize(coconut_image, target_size)
        coconut_image = coconut_image / 255.0
        coconut_image = np.expand_dims(coconut_image, axis=0)
        mask = unet_model.predict(coconut_image)[0]
        mask = (mask > 0.5).astype(np.uint8)
        return mask
    except Exception as e:
        st.error(f"Error segmenting coconut: {e}")
        return np.zeros((target_size[1], target_size[0]), dtype=np.uint8)


def process_image(image):
    try:
        original_image = image.copy()
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        results = yolo_model(pil_image)
        boxes = results.xyxy[0].numpy()
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            coconut_crop = image[y1:y2, x1:x2]
            if coconut_crop.size == 0:
                continue
            mask = segment_coconut(coconut_crop)
            mask_resized = cv2.resize(
                mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR
            )
            color_mask = np.zeros_like(image[y1:y2, x1:x2])
            color_mask[mask_resized == 1] = [0, 0, 255]
            original_image[y1:y2, x1:x2] = cv2.addWeighted(
                original_image[y1:y2, x1:x2], 0.7, color_mask, 0.3, 0
            )
            cv2.rectangle(
                original_image, (x1, y1), (x2, y2), (0, 255, 0), 2
            )  # Bounding box in green
        return original_image
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return image


def process_batch_images(images):
    processed_images = []
    for image in images:
        processed_image = process_image(image)
        processed_images.append(processed_image)
    return processed_images


def live_detection_and_segmentation():
    cap = cv2.VideoCapture(1)
    stframe = st.empty()
    stop_button = st.button("Stop Live Detection")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = process_image(frame)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB", use_column_width=True)
        if stop_button:
            break
    cap.release()


def main():
    st.title("Coconut Vision AI 🥥")
    st.subheader("Detection and Segmentation of Aceria Guerreronis (Mandari) Disease")

    # Page selection
    page = st.sidebar.selectbox(
        "Select a page:", ["Detection and Segmentation", "Information"]
    )

    if page == "Detection and Segmentation":
        st.header("Detection and Segmentation 📷")

        col1, col2, col3 = st.columns([1, 1, 1])

        mode = st.session_state.get("mode", "Single Image")

        with col1:
            if st.button("Single Image"):
                mode = "Single Image"
                st.session_state["mode"] = mode
        with col2:
            if st.button("Batch of Images"):
                mode = "Batch of Images"
                st.session_state["mode"] = mode
        with col3:
            if st.button("Live Detection"):
                mode = "Live Detection and Segmentation"
                st.session_state["mode"] = mode

        st.info(f"Mode: {mode}")

        if mode == "Single Image":
            uploaded_file = st.file_uploader(
                "Upload an image", type=["jpg", "jpeg", "png", "bmp"]
            )
            if uploaded_file is not None:
                image_data = uploaded_file.read()
                image = cv2.imdecode(
                    np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR
                )
                if st.button("Run Detection and Segmentation"):
                    processed_image = process_image(image)
                    processed_image_rgb = cv2.cvtColor(
                        processed_image, cv2.COLOR_BGR2RGB
                    )
                    st.image(
                        processed_image_rgb,
                        caption="Processed Image",
                        use_column_width=True,
                    )

        elif mode == "Batch of Images":
            uploaded_files = st.file_uploader(
                "Upload multiple images",
                type=["jpg", "jpeg", "png", "bmp"],
                accept_multiple_files=True,
            )
            if uploaded_files:
                images = [
                    cv2.imdecode(
                        np.frombuffer(uploaded_file.read(), np.uint8), cv2.IMREAD_COLOR
                    )
                    for uploaded_file in uploaded_files
                ]
                if st.button("Run Detection and Segmentation"):
                    processed_images = process_batch_images(images)
                    for processed_image in processed_images:
                        processed_image_rgb = cv2.cvtColor(
                            processed_image, cv2.COLOR_BGR2RGB
                        )
                        st.image(
                            processed_image_rgb,
                            caption="Processed Image",
                            use_column_width=True,
                        )

        elif mode == "Live Detection and Segmentation":
            if st.button("Start Camera"):
                live_detection_and_segmentation()

    elif page == "Information":
        st.header("Aceria guerreronis (Mandari) Disease 🌴")
        st.write(
            "Aceria guerreronis, also known as the coconut mite, is a pest that affects coconuts. Here are some details:"
        )
        st.image(
            "/Users/akb/Downloads/CoconutMandari-2.JPG",
            caption="Coconut affected by Aceria guerreronis",
            use_column_width=True,
        )
        st.write(
            """
        - **Scientific Name:** Aceria guerreronis
        - **Common Name:** Coconut mite, Mandari
        - **Description:** The coconut mite is a pest that attacks the coconut palm, causing damage to the fruit and reducing the yield.
        - **Symptoms:** The mites infest the area under the perianth of young coconuts, causing necrosis and tissue damage.
        - **Control Methods:** Use of acaricides, biological control using natural predators, and proper agricultural practices.
        """
        )

        st.subheader("Economic Importance of Coconut in Kerala 🌴💰")
        st.write(
            """
        Coconuts play a crucial role in the economy of Kerala. They are not only a significant source of income for farmers but also a staple in the diet and culture of the region. Coconut production supports various industries, including oil, coir, and food products.
        
        **Health Benefits of Coconut:**
        - Rich in nutrients: Coconuts are packed with vitamins, minerals, and antioxidants.
        - Supports heart health: The healthy fats in coconuts can improve cholesterol levels.
        - Boosts energy: Coconut meat and water are excellent sources of energy.
        - Aids in digestion: Coconut fiber helps maintain a healthy digestive system.
        """
        )

        st.subheader("Major Crops in Kerala 🌾")
        crop_data = {
            "Coconut": 35,
            "Rubber": 25,
            "Paddy": 15,
            "Banana": 10,
            "Others": 15,
        }
        crops = list(crop_data.keys())
        percentages = list(crop_data.values())

        # Create interactive pie chart with Plotly
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=crops,
                    values=percentages,
                    hole=0.3,
                    pull=[0.2 if crop == "Coconut" else 0 for crop in crops],
                    textinfo="label+percent",
                    rotation=45,  # Rotate the chart for better view
                )
            ]
        )

        fig_pie.update_layout(
            title_text="Distribution of Major Crops in Kerala",
            annotations=[
                dict(text="Crops", x=0.5, y=0.5, font_size=20, showarrow=False)
            ],
            height=500,  # Adjust the height of the pie chart
        )

        fig_pie.update_traces(
            pull=[
                0.2 if crop == "Coconut" else 0 for crop in crops
            ],  # Pull out Coconut slice
            marker=dict(
                colors=["#FF6347", "#4682B4", "#3CB371", "#FFD700", "#D3D3D3"]
            ),  # Colors
            rotation=45,  # Rotate chart
            textinfo="label+percent",
            showlegend=True,
            hoverinfo="label+percent",
        )

        st.plotly_chart(fig_pie, use_container_width=True)

        st.write(
            "Coconut accounts for a significant portion of the crop production in Kerala, making it an essential part of the state's economy."
        )

        st.subheader("Aceria guerreronis (Mandari) Disease 🌴🐛")
        st.write(
            """
        Aceria guerreronis, commonly known as the coconut mite or Mandari mite, is a significant pest affecting coconut palms. It has caused substantial damage to coconut plantations in Kerala and other parts of the world.

        **Impact of the Disease:**
        - Reduces coconut yield by damaging the fruit.
        - Causes necrosis and tissue damage, leading to premature fruit drop.
        - Affects the economic stability of coconut farmers.

        **Geographical Spread:**
        - The disease is prevalent in many coconut-growing regions, including Kerala, India.
        """
        )


if __name__ == "__main__":
    main()
