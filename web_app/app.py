
# Import the libraries required for the Flask application
from flask import Flask, render_template, request
import os
import cv2
import base64
import urllib.request
import tempfile
import numpy as np
import onnxruntime as ort

# Create the Flask application
app = Flask(__name__)

# Set the maximum image upload size to 4 MB
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# Hugging Face URL containing the trained ONNX model
MODEL_URL = (
    "https://huggingface.co/dorcassedinam12/"
    "sedinam-ai-face-detection-model/resolve/main/"
    "sedinam_best.onnx?download=true"
)

# Store the downloaded model in the temporary directory
MODEL_PATH = os.path.join(
    tempfile.gettempdir(),
    "sedinam_best.onnx"
)

# Download the model if it is not already available
if not os.path.exists(MODEL_PATH):
    print("Downloading the ONNX model from Hugging Face...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("ONNX model downloaded successfully.")

# Load the ONNX model using CPU execution
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

# Get the model input name
input_name = session.get_inputs()[0].name

# Display the homepage
@app.route("/")
def home():
    return render_template("index.html")


# Resize an image while preserving its aspect ratio
def preprocess_image(image):
    # Get the original image dimensions
    original_height, original_width = image.shape[:2]

    # Calculate the resize ratio
    ratio = min(640 / original_width, 640 / original_height)

    # Calculate the resized dimensions
    new_width = int(round(original_width * ratio))
    new_height = int(round(original_height * ratio))

    # Resize the image
    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    # Calculate the padding
    pad_width = 640 - new_width
    pad_height = 640 - new_height

    left = int(round(pad_width / 2 - 0.1))
    right = pad_width - left
    top = int(round(pad_height / 2 - 0.1))
    bottom = pad_height - top

    # Add padding to create a 640 by 640 image
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

    # Normalize pixel values
    normalized = rgb_image.astype(np.float32) / 255.0

    # Convert image from HWC to CHW format
    input_tensor = np.transpose(normalized, (2, 0, 1))

    # Add the batch dimension
    input_tensor = np.expand_dims(input_tensor, axis=0)

    return input_tensor, ratio, left, top


# Process an uploaded image
@app.route("/predict", methods=["POST"])
def predict():

    # Check whether an image was uploaded
    if "image" not in request.files:
        return "No image was uploaded.", 400

    file = request.files["image"]

    # Check whether a file was selected
    if file.filename == "":
        return "Please select an image.", 400

    try:
        # Read the uploaded image into memory
        image_bytes = file.read()

        # Decode the image using OpenCV
        image_array = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        # Check whether the uploaded file is valid
        if image is None:
            return "Invalid image file. Please upload a valid image.", 400

        # Get the original image dimensions
        original_height, original_width = image.shape[:2]

        # Prepare the image for ONNX inference
        input_tensor, ratio, pad_left, pad_top = preprocess_image(image)

        # Run face detection using ONNX Runtime
        outputs = session.run(
            None,
            {input_name: input_tensor}
        )

        # Get the detection output
        predictions = outputs[0][0]

        # Prepare detection details
        detection_details = []

        # Process each detected face
        for detection in predictions:

            # Extract bounding box, confidence and class
            x1, y1, x2, y2, confidence, class_id = detection

            # Ignore detections below the confidence threshold
            if confidence < 0.25:
                continue

            # Ignore unexpected classes
            if int(class_id) != 0:
                continue

            # Remove the letterbox padding and resize coordinates
            x1 = int((x1 - pad_left) / ratio)
            y1 = int((y1 - pad_top) / ratio)
            x2 = int((x2 - pad_left) / ratio)
            y2 = int((y2 - pad_top) / ratio)

            # Keep the coordinates within the original image
            x1 = max(0, min(x1, original_width - 1))
            y1 = max(0, min(y1, original_height - 1))
            x2 = max(0, min(x2, original_width - 1))
            y2 = max(0, min(y2, original_height - 1))

            # Draw the detection rectangle
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (255, 180, 0),
                2
            )

            # Prepare the confidence label
            label = f"Sedinam {confidence * 100:.2f}%"

            # Draw the label on the image
            cv2.putText(
                image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 180, 0),
                2
            )

            # Save the detection details
            detection_details.append({
                "class_name": "Sedinam",
                "confidence": round(float(confidence) * 100, 2)
            })

        # Convert the result image into JPEG format
        success, encoded_image = cv2.imencode(".jpg", image)

        if not success:
            return "Could not generate the detection result.", 500

        # Convert the result image into Base64
        result_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        # Display the detection results
        return render_template(
            "index.html",
            result_image=result_base64,
            detection_details=detection_details,
            total_detections=len(detection_details)
        )

    except Exception as error:
        # Report unexpected processing errors
        print("Detection error:", error)
        return "An error occurred while processing the image.", 500


# Handle files that exceed the upload limit
@app.errorhandler(413)
def file_too_large(error):
    return "Image is too large. Please upload an image smaller than 4 MB.", 413


# Start the local development server
if __name__ == "__main__":
    app.run(debug=True)
