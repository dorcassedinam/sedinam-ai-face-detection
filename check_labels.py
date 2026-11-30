
# Import libraries for checking YOLO annotation files
from pathlib import Path
from collections import Counter

# Define the complete dataset directory
project_dir = Path(__file__).resolve().parent
dataset_dir = project_dir / "face_dataset_complete"

# Store results from all dataset splits
all_class_ids = Counter()
total_boxes = 0
empty_labels = []
invalid_labels = []
box_widths = []
box_heights = []

# Inspect training, validation and testing labels
for split in ["train", "val", "test"]:

    # Locate the label folder for this split
    label_dir = dataset_dir / "labels" / split
    label_files = list(label_dir.glob("*.txt"))

    split_boxes = 0

    for label_file in label_files:

        # Read each YOLO annotation file
        lines = label_file.read_text(encoding="utf-8").strip().splitlines()

        # Identify empty annotation files
        if not lines or lines == [""]:
            empty_labels.append(f"{split}/{label_file.name}")
            continue

        for line in lines:
            values = line.split()

            # YOLO detection labels must contain five values
            if len(values) != 5:
                invalid_labels.append(
                    f"{split}/{label_file.name}: {line}"
                )
                continue

            try:
                # Convert annotation values to numbers
                class_id = int(values[0])
                x_center, y_center, width, height = map(float, values[1:])

                # Check whether bounding-box values are valid
                if not (
                    0 <= x_center <= 1
                    and 0 <= y_center <= 1
                    and 0 < width <= 1
                    and 0 < height <= 1
                    and 0 <= x_center - width / 2
                    and x_center + width / 2 <= 1
                    and 0 <= y_center - height / 2
                    and y_center + height / 2 <= 1
                ):
                    invalid_labels.append(
                        f"{split}/{label_file.name}: {line}"
                    )
                    continue

                # Record valid annotation information
                all_class_ids[class_id] += 1
                box_widths.append(width)
                box_heights.append(height)
                split_boxes += 1
                total_boxes += 1

            except ValueError:
                invalid_labels.append(
                    f"{split}/{label_file.name}: {line}"
                )

    print(f"\n{split.upper()} LABEL SUMMARY")
    print(f"Label files: {len(label_files)}")
    print(f"Valid bounding boxes: {split_boxes}")

# Display the overall inspection results
print("\n========== OVERALL LABEL INSPECTION ==========")
print("Total valid bounding boxes:", total_boxes)
print("Class distribution:", dict(all_class_ids))
print("Empty label files:", len(empty_labels))
print("Invalid annotations:", len(invalid_labels))

# Display average bounding-box dimensions
if box_widths:
    print("Average box width:", round(sum(box_widths) / len(box_widths), 4))
    print("Average box height:", round(sum(box_heights) / len(box_heights), 4))

# Show examples of invalid annotations
if invalid_labels:
    print("\nFirst 10 invalid annotations:")
    for item in invalid_labels[:10]:
        print(item)

# Show examples of empty label files
if empty_labels:
    print("\nFirst 10 empty label files:")
    for item in empty_labels[:10]:
        print(item)
