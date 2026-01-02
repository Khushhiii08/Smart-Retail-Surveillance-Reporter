import os
import cv2
import albumentations as A
from tqdm import tqdm

# =================== PATHS ===================
IMAGE_DIR = "/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/hands/images"
LABEL_DIR = "/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/hands/labels"

OUT_IMAGE_DIR = "/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/hands/images_aug"
OUT_LABEL_DIR = "/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/hands/labels_aug"

os.makedirs(OUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUT_LABEL_DIR, exist_ok=True)

AUGS_PER_IMAGE = 8
IMG_SIZE = 640

# =================== AUGMENTATION ===================
transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.7),
        A.HueSaturationValue(p=0.5),
        A.MotionBlur(p=0.3),
        A.GaussianBlur(p=0.3),
        A.Rotate(limit=8, p=0.5),
        A.Perspective(scale=(0.02, 0.05), p=0.4),
        A.Resize(640, 640),
    ],
    bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3,
        clip=True,                   # 🔥 IMPORTANT
        filter_invalid_bboxes=True   # 🔥 IMPORTANT
    )
)

# =================== HELPERS ===================
def clamp(val, minv=0.0, maxv=1.0):
    return max(minv, min(maxv, val))

def load_labels(label_path):
    boxes, classes = [], []

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            c, x, y, w, h = map(float, parts[:5])

            x = clamp(x)
            y = clamp(y)
            w = clamp(w)
            h = clamp(h)

            if w <= 0 or h <= 0:
                continue

            boxes.append([x, y, w, h])
            classes.append(int(c))

    return boxes, classes

def save_labels(path, boxes, classes):
    with open(path, "w") as f:
        for c, b in zip(classes, boxes):
            f.write(f"{c} {' '.join(map(str, b))}\n")

# =================== MAIN ===================
images = [f for f in os.listdir(IMAGE_DIR) if f.endswith((".jpg", ".png"))]

for img_name in tqdm(images):
    img_path = os.path.join(IMAGE_DIR, img_name)
    lbl_path = os.path.join(
        LABEL_DIR,
        img_name.replace(".jpg", ".txt").replace(".png", ".txt")
    )

    if not os.path.exists(lbl_path):
        continue

    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    boxes, classes = load_labels(lbl_path)

    for i in range(AUGS_PER_IMAGE):
        try:
            augmented = transform(
                image=image,
                bboxes=boxes,
                class_labels=classes
            )
        except Exception:
            continue

        if len(augmented["bboxes"]) == 0:
            continue

        out_img = f"{img_name[:-4]}_aug{i}.jpg"
        out_lbl = f"{img_name[:-4]}_aug{i}.txt"

        cv2.imwrite(
            os.path.join(OUT_IMAGE_DIR, out_img),
            cv2.cvtColor(augmented["image"], cv2.COLOR_RGB2BGR)
        )

        save_labels(
            os.path.join(OUT_LABEL_DIR, out_lbl),
            augmented["bboxes"],
            augmented["class_labels"]
        )

print("✅ DONE: Augmented images generated")