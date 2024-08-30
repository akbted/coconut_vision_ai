import os
import cv2


# Function to load, preprocess, and scale the image while preserving color
def load_and_preprocess_images(input_directory, output_directory, new_size=(416, 416)):
    # Create the output directory if it doesn't exist
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # List all files in the input directory
    file_names = [
        f
        for f in os.listdir(input_directory)
        if os.path.isfile(os.path.join(input_directory, f))
    ]

    # Iterate over all files and preprocess them
    for file_name in file_names:
        # Load the original image
        image_path = os.path.join(input_directory, file_name)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read image: {image_path}")
            continue

        try:
            # Preprocessing steps
            # 1. Denoising (using Gaussian blur)
            denoised_image = cv2.GaussianBlur(image, (5, 5), 0)

            # 2. Color correction (apply histogram equalization to each channel)
            equalized_channels = [
                cv2.equalizeHist(denoised_image[:, :, i]) for i in range(3)
            ]
            equalized_image = cv2.merge(equalized_channels)

            # 3. Contrast enhancement (using CLAHE)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced_channels = [
                clahe.apply(equalized_image[:, :, i]) for i in range(3)
            ]
            enhanced_image = cv2.merge(enhanced_channels)

            # Resize the preprocessed image
            resized_image = cv2.resize(enhanced_image, new_size)

            # Save the preprocessed image to the output directory
            output_path = os.path.join(output_directory, file_name)
            cv2.imwrite(output_path, resized_image)

            print(f"Preprocessed and saved: {output_path}")

        except Exception as e:
            print(f"Error processing image {file_name}: {e}")


# Driver code
input_directory = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/raw"
output_directory = "/Users/akb/Desktop/DS/BIA/Projects/coconut-vision-ai/data/Preprocessed_data/rescaled_increased_quality"
load_and_preprocess_images(input_directory, output_directory, new_size=(512, 512))
