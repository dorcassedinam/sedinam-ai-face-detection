
from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import uuid

# Create the Flask application
app = Flask(__name__)

# Configure the upload folder
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Define and load the trained YOLO model
MODEL_PATH = os.path.join("models", "sedinam_best.pt")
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
        return "No image was uploaded."

    file = request.files["image"]

    if file.filename == "":
        return "Please select an image."

    # Generate a unique filename to avoid overwriting uploads
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(image_path)

    # Run face detection using the trained YOLO model
    results = model.predict(
        source=image_path,
        conf=0.25,
        save=False
    )

    # Get the detected face information
    detections = results[0].boxes

    # Generate an image with bounding boxes
    result_image = results[0].plot()

    # Save the detection result
    result_filename = f"result_{filename.rsplit('.', 1)[0]}.jpg"
    result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_filename)

    import cv2
    cv2.imwrite(result_path, result_image)

    # Prepare detection details
    detection_details = []

    for box in detections:
        confidence = float(box.conf[0])
        detection_details.append({
            "class_name": "Sedinam",
            "confidence": round(confidence * 100, 2)
        })

    # Display the result
    return render_template(
        "index.html",
        result_image=result_filename,
        detection_details=detection_details,
        total_detections=len(detections)
    )

# Start the development server
if __name__ == "__main__":
    app.run(debug=True)
