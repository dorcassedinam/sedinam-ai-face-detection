
import json
import time
import requests
from pathlib import Path
from io import BytesIO
from PIL import Image
from tqdm import tqdm

# Set up project paths
BASE_DIR = Path(__file__).parent
NDJSON_FILE = BASE_DIR / "face_recognition_dataset.ndjson"
FAILED_FILE = BASE_DIR / "failed_downloads.txt"
DATASET_DIR = BASE_DIR / "face_dataset"

# Read failed image filenames from the failure report
failed_names = set()

with open(FAILED_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            failed_names.add(line.split(":")[0].split("/", 1)[1])

# Read the original dataset records
records = []

with open(NDJSON_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

# Select only the failed image records
retry_records = [
    record for record in records
    if record.get("type") == "image"
    and Path(record["file"]).name in failed_names
]

session = requests.Session()
remaining_failures = []

print(f"Images selected for recovery: {len(retry_records)}")

# Retry failed images
for record in tqdm(retry_records, desc="Retrying downloads"):

    # Get image information
    image_name = Path(record["file"]).name
    split = record["split"]
    image_url = record["url"]
    boxes = record.get("annotations", {}).get("boxes", [])

    # Set image and label locations
    image_path = DATASET_DIR / "images" / split / image_name
    label_path = DATASET_DIR / "labels" / split / (
        Path(image_name).stem + ".txt"
    )

    # Skip an image if it has already been recovered
    try:
        if image_path.exists():
            with Image.open(image_path) as img:
                img.verify()

            if label_path.exists():
                continue
    except Exception:
        image_path.unlink(missing_ok=True)

    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = False

    # Try downloading up to 8 times
    for attempt in range(8):
        try:
            response = session.get(
                image_url,
                timeout=(30, 120)
            )
            response.raise_for_status()

            # Verify the downloaded image
            image_data = response.content

            with Image.open(BytesIO(image_data)) as img:
                img.verify()

            # Save the image
            image_path.write_bytes(image_data)
            downloaded = True
            break

        except Exception as error:
            print(
                f"\nAttempt {attempt + 1}/8 failed for "
                f"{image_name}: {error}"
            )

            if attempt < 7:
                time.sleep(5 * (attempt + 1))

    if not downloaded:
        remaining_failures.append(image_name)
        continue

    # Generate YOLO annotation labels
    label_lines = []

    for box in boxes:
        class_id, center_x, center_y, width, height = box

        label_lines.append(
            f"{int(class_id)} "
            f"{center_x} {center_y} {width} {height}"
        )

    label_path.write_text(
        "\n".join(label_lines) + "\n",
        encoding="utf-8"
    )

# Report results
print("\n========== RETRY RESULTS ==========")
print(f"Images attempted: {len(retry_records)}")
print(f"Still missing: {len(remaining_failures)}")
print(
    f"Successfully recovered: "
    f"{len(retry_records) - len(remaining_failures)}"
)

# Update the failure report
if remaining_failures:
    FAILED_FILE.write_text(
        "\n".join(
            f"train/{name}" for name in remaining_failures
        ),
        encoding="utf-8"
    )
else:
    FAILED_FILE.unlink(missing_ok=True)
    print("All previously failed images have been recovered!")
