
from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2
import base64

# Create the Flask application
app = Flask(__name__)

# Set the maximum image upload size to 4 MB
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# Locate and load the trained YOLO model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sedinam_best.pt")

model = YOLO(MODEL_PATH)


# Display the homepage
@app.route("/")
def home():
    return render_template("index.html")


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
        # Read the uploaded image directly into memory
        image_bytes = file.read()

        # Convert the image bytes into an OpenCV image
        import numpy as np
        image_array = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        # Check whether the uploaded file is a valid image
        if image is None:
            return "Invalid image file. Please upload a valid image.", 400

        # Run face detection using the trained YOLO model
        results = model.predict(
            source=image,
            conf=0.25,
            save=False
        )

        # Get detected face information
        detections = results[0].boxes

        # Generate an image containing detection boxes
        result_image = results[0].plot()

        # Convert the processed image into JPEG format in memory
        success, encoded_image = cv2.imencode(".jpg", result_image)

        if not success:
            return "Could not generate the detection result.", 500

        # Convert the processed image into Base64
        result_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        # Prepare detection details
        detection_details = []

        for box in detections:
            confidence = float(box.conf[0])

            detection_details.append({
                "class_name": "Sedinam",
                "confidence": round(confidence * 100, 2)
            })

        # Display the detection results
        return render_template(
            "index.html",
            result_image=result_base64,
            detection_details=detection_details,
            total_detections=len(detections)
        )

    except Exception as error:
        # Report unexpected image-processing errors
        print("Detection error:", error)
        return "An error occurred while processing the image.", 500


# Handle files that exceed the upload limit
@app.errorhandler(413)
def file_too_large(error):
    return "Image is too large. Please upload an image smaller than 4 MB.", 413


# Start the local development server
if __name__ == "__main__":
    app.run(debug=True)
