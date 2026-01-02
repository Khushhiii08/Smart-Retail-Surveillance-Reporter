import os
import shutil
from collections import defaultdict
import yaml

# ================= CONFIG =================
SRC_DATASET = "/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/Reliance"
DST_DATASET = "/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/Reliance_min5"
MIN_INSTANCES = 5
SPLITS = ["train", "valid"]
# =========================================

# ---------- STEP 1: Count classes (TRAIN ONLY) ----------
class_counts = defaultdict(int)

train_label_dir = os.path.join(SRC_DATASET, "train/labels")

for file in os.listdir(train_label_dir):
    if not file.endswith(".txt"):
        continue
    with open(os.path.join(train_label_dir, file)) as f:
        for line in f:
            cls = int(line.split()[0])
            class_counts[cls] += 1

print("\nClass counts:")
for cls in sorted(class_counts):
    print(f"{cls:3} | count = {class_counts[cls]}")

# ---------- STEP 2: Select kept classes ----------
kept_classes = {
    cls for cls, count in class_counts.items()
    if count >= MIN_INSTANCES
}

print(f"\n✅ Kept classes: {len(kept_classes)} / {len(class_counts)}")

# ---------- STEP 3: Remap class IDs ----------
class_id_map = {
    old_id: new_id
    for new_id, old_id in enumerate(sorted(kept_classes))
}

# ---------- STEP 4: Process all splits ----------
total_images = 0

for split in SPLITS:
    src_img_dir = os.path.join(SRC_DATASET, split, "images")
    src_lbl_dir = os.path.join(SRC_DATASET, split, "labels")

    if not os.path.exists(src_lbl_dir):
        continue

    dst_img_dir = os.path.join(DST_DATASET, split, "images")
    dst_lbl_dir = os.path.join(DST_DATASET, split, "labels")

    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    kept_images = set()

    for file in os.listdir(src_lbl_dir):
        if not file.endswith(".txt"):
            continue

        src_label_path = os.path.join(src_lbl_dir, file)
        dst_label_path = os.path.join(dst_lbl_dir, file)

        new_lines = []

        with open(src_label_path) as f:
            for line in f:
                parts = line.strip().split()
                old_cls = int(parts[0])

                if old_cls in class_id_map:
                    parts[0] = str(class_id_map[old_cls])
                    new_lines.append(" ".join(parts))

        if new_lines:
            with open(dst_label_path, "w") as f:
                f.write("\n".join(new_lines))

            img_name = file.replace(".txt", ".jpg")
            kept_images.add(img_name)

    # Copy images
    for img in kept_images:
        src_img = os.path.join(src_img_dir, img)
        dst_img = os.path.join(dst_img_dir, img)
        if os.path.exists(src_img):
            shutil.copy(src_img, dst_img)

    print(f"🖼 {split}: images kept = {len(kept_images)}")
    total_images += len(kept_images)

# ---------- STEP 5: Write data.yaml ----------
with open(os.path.join(SRC_DATASET, "data.yaml")) as f:
    data = yaml.safe_load(f)

new_names = [
    name for i, name in enumerate(data["names"])
    if i in kept_classes
]

new_data = {
    "path": os.path.abspath(DST_DATASET),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images" if os.path.exists(os.path.join(DST_DATASET, "test")) else None,
    "nc": len(new_names),
    "names": new_names
}

# Remove None entries
new_data = {k: v for k, v in new_data.items() if v is not None}

with open(os.path.join(DST_DATASET, "data.yaml"), "w") as f:
    yaml.dump(new_data, f, sort_keys=False)

print(f"\n📁 Dataset created at: {os.path.abspath(DST_DATASET)}")
print(f"📊 Total images kept: {total_images}")