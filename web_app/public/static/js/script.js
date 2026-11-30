
// Get the upload elements
const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");
const clearButton = document.getElementById("clearButton");
const uploadBox = document.getElementById("uploadBox");

// Get the camera elements
const openCameraButton = document.getElementById("openCameraButton");
const cameraContainer = document.getElementById("cameraContainer");
const cameraPreview = document.getElementById("cameraPreview");
const captureButton = document.getElementById("captureButton");
const closeCameraButton = document.getElementById("closeCameraButton");
const cameraCanvas = document.getElementById("cameraCanvas");

// Store the active camera stream
let cameraStream = null;

// Display a selected image
function showImage(file) {
    if (!file) return;

    // Release the previous preview URL
    if (imagePreview.dataset.objectUrl) {
        URL.revokeObjectURL(imagePreview.dataset.objectUrl);
    }

    // Create and display the new preview
    const imageURL = URL.createObjectURL(file);
    imagePreview.src = imageURL;
    imagePreview.dataset.objectUrl = imageURL;

    previewContainer.style.display = "block";
    uploadBox.querySelector("h3").textContent = file.name;
}

// Handle normal image selection
imageInput.addEventListener("change", function () {
    showImage(this.files[0]);
});

// Handle drag-and-drop
uploadBox.addEventListener("dragover", function (event) {
    event.preventDefault();
    uploadBox.classList.add("drag-active");
});

uploadBox.addEventListener("dragleave", function () {
    uploadBox.classList.remove("drag-active");
});

uploadBox.addEventListener("drop", function (event) {
    event.preventDefault();
    uploadBox.classList.remove("drag-active");

    const file = event.dataTransfer.files[0];

    if (file) {
        // Transfer the dropped file to the upload input
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        imageInput.files = dataTransfer.files;

        showImage(file);
    }
});

// Open the device camera
openCameraButton.addEventListener("click", async function () {
    try {
        // Request permission to use the camera
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });

        // Display the live camera feed
        cameraPreview.srcObject = cameraStream;
        cameraContainer.style.display = "block";

    } catch (error) {
        alert("Unable to access the camera. Please check your camera permission.");
        console.error("Camera error:", error);
    }
});

// Capture a photo from the camera
captureButton.addEventListener("click", function () {

    // Set canvas dimensions to match the camera
    cameraCanvas.width = cameraPreview.videoWidth;
    cameraCanvas.height = cameraPreview.videoHeight;

    // Draw the camera image onto the canvas
    const context = cameraCanvas.getContext("2d");
    context.drawImage(
        cameraPreview,
        0,
        0,
        cameraCanvas.width,
        cameraCanvas.height
    );

    // Convert the captured image into a file
    cameraCanvas.toBlob(function (blob) {
        if (!blob) {
            alert("Could not capture the image. Please try again.");
            return;
        }

        const capturedFile = new File(
            [blob],
            "camera_capture.jpg",
            { type: "image/jpeg" }
        );

        // Place the captured image in the upload input
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(capturedFile);
        imageInput.files = dataTransfer.files;

        // Display the captured image
        showImage(capturedFile);

        // Close the camera
        stopCamera();

    }, "image/jpeg");
});

// Stop the camera safely
function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    cameraPreview.srcObject = null;
    cameraContainer.style.display = "none";
}

// Close the camera
closeCameraButton.addEventListener("click", stopCamera);

// Clear the selected image
clearButton.addEventListener("click", function () {
    imageInput.value = "";
    imagePreview.src = "";

    if (imagePreview.dataset.objectUrl) {
        URL.revokeObjectURL(imagePreview.dataset.objectUrl);
        delete imagePreview.dataset.objectUrl;
    }

    previewContainer.style.display = "none";
    uploadBox.querySelector("h3").textContent = "Upload Your Image";
});

// Stop the camera if the page is closed
window.addEventListener("beforeunload", stopCamera);

// Display a loading message when face detection starts
const uploadForm = document.querySelector("form");
const detectButton = document.getElementById("detectButton");

uploadForm.addEventListener("submit", function (event) {

    // Stop immediate submission so the loading message can appear
    event.preventDefault();

    // Disable the button and update its text
    detectButton.disabled = true;
    detectButton.textContent = "AI is Detecting Faces...";

    // Allow the browser to display the loading message before submitting
    setTimeout(function () {
        uploadForm.submit();
    }, 150);

});

uploadForm.addEventListener("submit", function () {

    // Prevent multiple submissions while detection is running
    detectButton.disabled = true;
    detectButton.textContent = "AI is Detecting Faces...";

});