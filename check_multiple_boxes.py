from pathlib import Path
from PIL import Image

# Locate the training images and labels
IMAGE_DIR = Path("face_dataset_complete/images/train")
LABEL_DIR = Path("face_dataset_complete/labels/train")

# List the four images to inspect
files = [
    "IMG_4588",
    "IMG_5377",
    "IMG_6284",
    "TKEK7572"
]

# Calculate the bounding-box dimensions in pixels
for name in files:
    print(f"\n========== {name} ==========")

    # Locate the image file
    image_path = next(IMAGE_DIR.glob(name + ".*"), None)

    if image_path is None:
        print("Image not found.")
        continue

    # Get the image dimensions
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    print(f"Image size: {image_width} x {image_height}")

    # Read the corresponding annotation
    label_path = LABEL_DIR / f"{name}.txt"

    for index, line in enumerate(label_path.read_text().splitlines(), start=1):
        class_id, xc, yc, width, height = map(float, line.split())

        # Convert normalized box dimensions into pixels
        box_width = width * image_width
        box_height = height * image_height

        print(
            f"Box {index}: "
            f"{box_width:.2f} x {box_height:.2f} pixels"
        )