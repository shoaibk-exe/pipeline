import os
import cv2
from tqdm import tqdm  # Optional, install via: pip install tqdm

def yolobbox2bbox(x, y, w, h, img_width, img_height):
    """
    Convert YOLO format (x, y, w, h) to (xmin, ymin, xmax, ymax)
    """
    xmin = int((x - w / 2) * img_width)
    ymin = int((y - h / 2) * img_height)
    xmax = int((x + w / 2) * img_width)
    ymax = int((y + h / 2) * img_height)

    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(img_width - 1, xmax)
    ymax = min(img_height - 1, ymax)

    return xmin, ymin, xmax, ymax

# Define class labels
categories = {
    'normal': 2,
    'pickitem': 1,

}

# Base folders
base_img_folder = 'rgb-images'
base_label_folder = 'labels'
annotated_img_folder = 'annotated-images'

# Process each category
for category, class_label in categories.items():
    category_img_path = os.path.join(base_img_folder, category)
    category_label_path = os.path.join(base_label_folder, category)
    category_annotated_path = os.path.join(annotated_img_folder, category)

    # Create base output directories
    os.makedirs(category_label_path, exist_ok=True)
    os.makedirs(category_annotated_path, exist_ok=True)

    # Iterate video folders
    for video_folder in tqdm(os.listdir(category_img_path), desc=f"Processing {category}"):
        video_img_dir = os.path.join(category_img_path, video_folder)
        if not os.path.isdir(video_img_dir):
            continue

        video_label_dir = os.path.join(category_label_path, video_folder)
        video_annotated_dir = os.path.join(category_annotated_path, video_folder)
        os.makedirs(video_label_dir, exist_ok=True)
        os.makedirs(video_annotated_dir, exist_ok=True)

        # Process each image
        for frame_name in sorted(os.listdir(video_img_dir)):
            if not frame_name.endswith('.jpg'):
                continue

            image_path = os.path.join(video_img_dir, frame_name)
            annotation_path = os.path.splitext(image_path)[0] + ".txt"

            if not os.path.exists(annotation_path) or os.path.getsize(annotation_path) == 0:
                continue  # Skip if annotation missing or empty

            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                continue

            height, width = image.shape[:2]

            try:
                with open(annotation_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
            except UnicodeDecodeError:
                print(f"UnicodeDecodeError in: {annotation_path}")
                continue

            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                class_id, x_center, y_center, bbox_width, bbox_height = parts
                x_center = float(x_center)
                y_center = float(y_center)
                bbox_width = float(bbox_width)
                bbox_height = float(bbox_height)

                x_min, y_min, x_max, y_max = yolobbox2bbox(
                    x_center, y_center, bbox_width, bbox_height, width, height
                )
                converted_lines.append(f"{class_id} {x_min} {y_min} {x_max} {y_max}\n")

            # Write once per image if any annotations exist
            if converted_lines:
                converted_annotation_path = os.path.join(video_label_dir, frame_name.replace('.jpg', '.txt'))
                with open(converted_annotation_path, 'w') as f:
                    f.writelines(converted_lines)
