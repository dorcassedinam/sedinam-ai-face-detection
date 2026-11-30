
import json
import time
import requests
from pathlib import Path
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# Project folders
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "face_dataset"
NDJSON_FILE = BASE_DIR / "face_recognition_dataset.ndjson"

# Images without annotations will be excluded
SKIP_FILES = {
    "IMG_5950_frame_002.webp",
    "IMG_5443_frame_005.webp",
    "IMG_1690 - Copy.jpg",
    "IMG_5436.jpg",
    "IMG_4207_frame_011.webp",
    "IMG_5443_frame_002.webp",
    "IMG_5401.jpg",
    "IMG_5443_frame_003.webp"
}

# Read the dataset records
records = []

with open(NDJSON_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

# Keep only image records
image_records = [
    record for record in records
    if record.get("type") == "image"
]

# Count results
counts = {"train": 0, "val": 0, "test": 0}
failed_downloads = []

# Create a download session
session = requests.Session()

print("Starting dataset recovery...")

for record in tqdm(image_records, desc="Processing images"):

    # Get image details
    image_name = Path(record["file"]).name
    split = record.get("split")
    image_url = record.get("url")
    boxes = record.get("annotations", {}).get("boxes", [])

    # Skip images without annotations
    if image_name in SKIP_FILES or not boxes:
        continue

    # Skip records with incomplete information
    if split not in counts or not image_url:
        continue

    # Set image and label paths
    image_path = DATASET_DIR / "images" / split / image_name
    label_path = DATASET_DIR / "labels" / split / (
        Path(image_name).stem + ".txt"
    )

    # Create required folders
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)

    # Check whether an existing image is valid
    image_valid = False

    if image_path.exists():
        try:
            with Image.open(image_path) as img:
                img.verify()
            image_valid = True
        except Exception:
            image_path.unlink(missing_ok=True)

    # Download only if the image is missing or invalid
    if not image_valid:

        downloaded = False

        for attempt in range(3):
            try:
                response = session.get(
                    image_url,
                    timeout=40
                )
                response.raise_for_status()

                # Verify downloaded image before saving
                image_data = response.content

                with Image.open(BytesIO(image_data)) as img:
                    img.verify()

                image_path.write_bytes(image_data)
                downloaded = True
                break

            except Exception as error:
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
                else:
                    failed_downloads.append(
                        f"{split}/{image_name}: {error}"
                    )

        if not downloaded:
            continue

    # Create the YOLO annotation label
    # Each line contains class_id, center_x, center_y, width, height
    label_lines = []

    for box in boxes:
        class_id, center_x, center_y, width, height = box

        label_lines.append(
            f"{int(class_id)} "
            f"{center_x} {center_y} {width} {height}"
        )

    # Save or repair the label file
    label_path.write_text(
        "\n".join(label_lines) + "\n",
        encoding="utf-8"
    )

    counts[split] += 1

# Display recovery results
print("\n========== RECOVERY RESULTS ==========")

for split, count in counts.items():
    print(f"{split.upper()}: {count} successfully processed images")

print(f"\nTOTAL: {sum(counts.values())} images")
print(f"FAILED DOWNLOADS: {len(failed_downloads)}")

# Save failed downloads for later recovery if necessary
if failed_downloads:
    failure_file = BASE_DIR / "failed_downloads.txt"

    failure_file.write_text(
        "\n".join(failed_downloads),
        encoding="utf-8"
    )

    print(f"\nFailed download details saved to: {failure_file}")

else:
    print("\nAll annotated images have been recovered successfully!")
