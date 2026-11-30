from pathlib import Path
from PIL import Image, ImageDraw

# Define the image and label directories
IMAGE_DIR = Path("face_dataset_complete/images/train")
LABEL_DIR = Path("face_dataset_complete/labels/train")

# Define the four images to inspect
files = ["IMG_4588", "IMG_5377", "IMG_6284", "TKEK7572"]

# Create a folder for the visual previews
OUTPUT_DIR = Path("multiple_box_previews")
OUTPUT_DIR.mkdir(exist_ok=True)

# Draw each annotated bounding box on its image
for name in files:
    image_path = next(IMAGE_DIR.glob(name + ".*"), None)

    if image_path is None:
        print(f"Image not found: {name}")
        continue

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size
    label_path = LABEL_DIR / f"{name}.txt"

    # Read and draw all bounding boxes
    for index, line in enumerate(label_path.read_text().splitlines(), start=1):
        class_id, xc, yc, bw, bh = map(float, line.split())

        left = (xc - bw / 2) * width
        top = (yc - bh / 2) * height
        right = (xc + bw / 2) * width
        bottom = (yc + bh / 2) * height

        draw.rectangle(
            [left, top, right, bottom],
            outline="red",
            width=4
        )

        draw.text((left, max(0, top - 20)), f"Box {index}", fill="yellow")

    # Save the preview
    output_path = OUTPUT_DIR / f"{name}_preview.jpg"
    image.save(output_path)
    print(f"Saved: {output_path}")

print("\nAll previews generated.")