
# Import libraries for inspecting bounding boxes
from pathlib import Path
from PIL import Image

# Define the project and dataset directories
project_dir = Path(__file__).resolve().parent
dataset_dir = project_dir / "face_dataset_complete"

# List the four label files with invalid bounding boxes
invalid_files = [
    ("train", "IMG_2651 - Copy - Copy (2) - Copy.txt"),
    ("train", "IMG_6029.txt"),
    ("val", "IMG_4125_frame_002.txt"),
    ("val", "IMG_E6080.txt")
]

# Inspect each affected annotation and its corresponding image
for split, filename in invalid_files:

    # Locate the label file
    label_path = dataset_dir / "labels" / split / filename

    # Locate the corresponding image
    image_stem = Path(filename).stem
    image_dir = dataset_dir / "images" / split

    matching_images = list(image_dir.glob(image_stem + ".*"))

    print(f"\n========== {filename} ==========")

    if not matching_images:
        print("Corresponding image not found.")
        continue

    image_path = matching_images[0]

    # Read the original image dimensions
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    print(f"Image dimensions: {image_width} x {image_height}")

    # Read the YOLO annotation
    lines = label_path.read_text(encoding="utf-8").strip().splitlines()

    for line in lines:

        # Extract the bounding-box values
        class_id, x_center, y_center, width, height = line.split()

        x_center = float(x_center)
        y_center = float(y_center)
        width = float(width)
        height = float(height)

        # Calculate normalized bounding-box boundaries
        left = x_center - width / 2
        right = x_center + width / 2
        top = y_center - height / 2
        bottom = y_center + height / 2

        # Convert normalized boundaries into pixel coordinates
        print("Class ID:", class_id)
        print("Left:", round(left, 5))
        print("Right:", round(right, 5))
        print("Top:", round(top, 5))
        print("Bottom:", round(bottom, 5))

        print("Pixel boundaries:")
        print("Left:", round(left * image_width, 2))
        print("Right:", round(right * image_width, 2))
        print("Top:", round(top * image_height, 2))
        print("Bottom:", round(bottom * image_height, 2))
