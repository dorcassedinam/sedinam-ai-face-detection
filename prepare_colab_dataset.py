import zipfile
from pathlib import Path

# Define the cleaned dataset folder
DATASET_DIR = Path("face_dataset_complete")

# Define the output ZIP file
ZIP_PATH = Path("face_dataset_complete.zip")

# Count the files to be included
files = [
    path for path in DATASET_DIR.rglob("*")
    if path.is_file() and not path.name.endswith(".bak")
]

print(f"Files to package: {len(files)}")

# Create the ZIP archive without recompressing images
with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    compression=zipfile.ZIP_STORED
) as zip_file:

    # Add each dataset file while preserving folder structure
    for index, file_path in enumerate(files, start=1):
        zip_file.write(
            file_path,
            file_path.relative_to(DATASET_DIR.parent)
        )

        # Display progress
        if index % 100 == 0:
            print(f"Packaged {index}/{len(files)} files")

print("\nDataset packaging completed!")
print(f"ZIP file: {ZIP_PATH.resolve()}")
print(f"ZIP size: {ZIP_PATH.stat().st_size / (1024 ** 3):.2f} GB")