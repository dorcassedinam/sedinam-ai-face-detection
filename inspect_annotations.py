# Import Path to inspect dataset folders
from pathlib import Path

# Define the rebuilt dataset directory
project_dir = Path(__file__).resolve().parent
dataset_dir = project_dir / "face_dataset_complete"

# Check each dataset split
expected_counts = {
    "train": 667,
    "val": 82,
    "test": 83
}

total_images = 0
total_labels = 0

for split, expected in expected_counts.items():

    # Locate image and label folders
    image_dir = dataset_dir / "images" / split
    label_dir = dataset_dir / "labels" / split

    # Count image and label files
    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    # Find images without matching labels
    missing_labels = [
        image.name for image in images
        if not (label_dir / f"{image.stem}.txt").exists()
    ]

    # Find labels without matching images
    missing_images = [
        label.name for label in labels
        if not (image_dir / f"{label.stem}.*").exists()
    ]

    print(f"\n{split.upper()} DATASET")
    print(f"Expected images: {expected}")
    print(f"Actual images: {len(images)}")
    print(f"Actual labels: {len(labels)}")
    print(f"Images without labels: {len(missing_labels)}")
    print(f"Labels without images: {len(missing_images)}")

    total_images += len(images)
    total_labels += len(labels)

print("\nOVERALL DATASET")
print(f"Total images: {total_images}")
print(f"Total labels: {total_labels}")