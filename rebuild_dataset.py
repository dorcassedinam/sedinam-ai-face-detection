
# Import the libraries needed to rebuild the dataset
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image
from io import BytesIO


# Define the project and dataset folders
PROJECT_DIR = Path(__file__).resolve().parent
NDJSON_FILE = PROJECT_DIR / "face_recognition_dataset.ndjson"
SOURCE_DIR = PROJECT_DIR / "face_dataset"
OUTPUT_DIR = PROJECT_DIR / "face_dataset_complete"

# Set download retry options
MAX_RETRIES = 8
TIMEOUT = (30, 120)


# Load all records from the NDJSON file
records = []

with open(NDJSON_FILE, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        # Skip the dataset metadata record
        if record.get("type") == "dataset":
            continue

        # Skip images without bounding-box annotations
        if not record.get("annotations"):
            continue

        records.append(record)


# Group records by split and original filename
grouped_records = defaultdict(list)

for record in records:
    split = record["split"]
    filename = Path(record["file"]).name
    grouped_records[(split, filename)].append(record)


# Prepare folders for the rebuilt dataset
for split in ["train", "val", "test"]:
    (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


# Create a download session
session = requests.Session()

# Count rebuilding progress
total_records = len(records)
completed = 0
downloaded_duplicates = 0
failed_downloads = []


# Create YOLO label files from the dataset annotations
def create_yolo_label(record, label_path):

    # Get the list of YOLO bounding boxes
    boxes = record["annotations"]["boxes"]

    # Convert each bounding box into a text line
    lines = []

    for box in boxes:
        # Each box contains class ID, center coordinates, width and height
        class_id, x_center, y_center, width, height = box

        # Format the values for a YOLO label file
        lines.append(
            f"{int(class_id)} {x_center} {y_center} {width} {height}"
        )

    # Save the annotations to the label file
    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def download_image(url, destination):
    """Download and validate an image, retrying if necessary."""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(url, timeout=TIMEOUT)
            response.raise_for_status()

            # Verify that the downloaded content is a valid image
            image = Image.open(BytesIO(response.content))
            image.verify()

            # Save through a temporary file to avoid partial files
            temporary_path = destination.with_name(
                destination.name + ".tmp"
            )
            temporary_path.write_bytes(response.content)
            temporary_path.replace(destination)

            return True

        except Exception as error:
            print(
                f"Download attempt {attempt}/{MAX_RETRIES} failed: "
                f"{destination.name} - {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(min(attempt * 3, 20))

    return False


# Rebuild every annotated image record
for (split, filename), group in grouped_records.items():

    # The last record matches the version previously saved
    # under the original filename in the old dataset folder
    last_record = group[-1]

    source_image = SOURCE_DIR / "images" / split / filename
    destination_image = OUTPUT_DIR / "images" / split / filename

    if not source_image.exists():
        failed_downloads.append(
            f"{split}/{filename}: existing source image missing"
        )
        continue

    # Copy the existing image without modifying the old dataset
    shutil.copy2(source_image, destination_image)

    # Recreate its label from the matching NDJSON record
    destination_label = (
        OUTPUT_DIR / "labels" / split /
        f"{Path(filename).stem}.txt"
    )

    create_yolo_label(last_record, destination_label)

    completed += 1

    # Download earlier records in duplicate groups separately
    for duplicate_number, duplicate_record in enumerate(group[:-1], start=1):

        original_stem = Path(filename).stem
        extension = Path(filename).suffix

        # Give each duplicate a unique filename
        unique_filename = (
            f"{original_stem}__duplicate_{duplicate_number}{extension}"
        )

        duplicate_image = (
            OUTPUT_DIR / "images" / split / unique_filename
        )

        duplicate_label = (
            OUTPUT_DIR / "labels" / split /
            f"{Path(unique_filename).stem}.txt"
        )

        image_url = duplicate_record["url"]

        if download_image(image_url, duplicate_image):

            # Generate the correct label for this downloaded image
            create_yolo_label(duplicate_record, duplicate_label)

            downloaded_duplicates += 1
            completed += 1

        else:
            failed_downloads.append(
                f"{split}/{unique_filename}: download failed"
            )

    print(
        f"Progress: {completed}/{total_records} records rebuilt",
        end="\r"
    )


# Display the rebuilding summary
print("\n\nDATASET REBUILD SUMMARY")
print("----------------------")
print(f"Expected annotated records: {total_records}")
print(f"Records rebuilt: {completed}")
print(f"Duplicate images recovered: {downloaded_duplicates}")
print(f"Failed records: {len(failed_downloads)}")

# Save any failures for later recovery
if failed_downloads:
    failure_file = PROJECT_DIR / "rebuild_failed_images.txt"

    failure_file.write_text(
        "\n".join(failed_downloads),
        encoding="utf-8"
    )

    print(f"\nFailed records saved in: {failure_file}")

else:
    print("\nAll annotated images have been rebuilt successfully!")

