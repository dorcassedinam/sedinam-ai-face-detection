
import json
from pathlib import Path
from collections import defaultdict

# Load original dataset records
BASE_DIR = Path(__file__).parent
NDJSON_FILE = BASE_DIR / "face_recognition_dataset.ndjson"

records = []

with open(NDJSON_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

# Group annotated images by split and filename
grouped = defaultdict(list)

for record in records:
    if record.get("type") != "image":
        continue

    boxes = record.get("annotations", {}).get("boxes", [])

    if not boxes:
        continue

    name = Path(record["file"]).name
    split = record["split"]

    grouped[(split, name)].append(record)

# Display duplicate records
print("========== DUPLICATE DETAILS ==========")

for (split, name), items in grouped.items():

    if len(items) > 1:
        print(f"\nSplit: {split.upper()}")
        print(f"Filename: {name}")
        print(f"Number of records: {len(items)}")

        for index, item in enumerate(items, start=1):
            print(f"  Record {index}:")
            print(f"  URL: {item.get('url')}")
            print(f"  Dimensions: {item.get('width')} x {item.get('height')}")
            print(f"  Bounding boxes: {item.get('annotations', {}).get('boxes')}")

print("\n========== INSPECTION COMPLETE ==========")
