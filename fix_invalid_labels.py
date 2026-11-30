from pathlib import Path

# Locate the completed dataset's labels folder
BASE_DIR = Path("face_dataset_complete/labels")

# Define the four labels that need correction
corrections = {
    "train/IMG_2651 - Copy - Copy (2) - Copy.txt": "right",
    "train/IMG_6029.txt": "bottom",
    "val/IMG_4125_frame_002.txt": "bottom",
    "val/IMG_E6080.txt": "bottom",
}

# Correct only the boundary that slightly exceeds the image
for relative_path, edge in corrections.items():

    # Locate and read the label file
    file_path = BASE_DIR / relative_path
    values = file_path.read_text().strip().split()

    # Extract the YOLO bounding-box values
    class_id = values[0]
    x_center, y_center, width, height = map(float, values[1:])

    # Recalculate the box while keeping its other edge unchanged
    if edge == "right":
        left = x_center - width / 2
        width = 1.0 - left
        x_center = left + width / 2

    elif edge == "bottom":
        top = y_center - height / 2
        height = 1.0 - top
        y_center = top + height / 2

    # Save the corrected YOLO annotation
    corrected_label = (
        f"{class_id} {x_center:.8f} {y_center:.8f} "
        f"{width:.8f} {height:.8f}\n"
    )

    file_path.write_text(corrected_label)

    print(f"Corrected: {relative_path}")

print("\nAll four label files have been corrected.")