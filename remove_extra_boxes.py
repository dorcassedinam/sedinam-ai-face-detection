from pathlib import Path
import shutil

# Locate the training labels
LABEL_DIR = Path("face_dataset_complete/labels/train")

# Identify the four files with incorrect additional annotations
files = [
    "IMG_4588.txt",
    "IMG_5377.txt",
    "IMG_6284.txt",
    "TKEK7572.txt"
]

# Remove only the second annotation while preserving the original
for filename in files:
    file_path = LABEL_DIR / filename

    # Read all non-empty annotation lines
    lines = [
        line for line in file_path.read_text().splitlines()
        if line.strip()
    ]

    # Create a backup before modifying the file
    shutil.copy2(file_path, file_path.with_suffix(".txt.bak"))

    # Keep only the first, correct bounding box
    file_path.write_text(lines[0] + "\n")

    print(f"Removed incorrect extra box: {filename}")

print("\nAll four incorrect annotations have been removed.")