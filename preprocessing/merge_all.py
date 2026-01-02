import shutil
import yaml
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# =============== CONFIG ===============
BASE_ROOT = Path("/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/Reliance")

SOURCE_ROOTS = [
    Path("/Users/jolliojelly/Downloads/PROJECTS/SmartRetailSurveillanceReporter/datasets/hands"),
]

SPLIT_RATIO = 0.85
SEED = 42

COPY_MODE = "move"
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]
SKIP_EXISTING_IMAGES = False

# Keep folder name as "valid", but YAML key must still be "val:" [web:3]
BASE_VAL_DIRNAME = "valid"
# =====================================


# ---------------- YAML helpers ----------------
def load_yaml(p: Path):
    with open(p, "r") as f:
        return yaml.safe_load(f) or {}


def save_yaml(data, p: Path):
    with open(p, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def find_yaml(root: Path) -> Path:
    p = root / "data.yaml"
    if p.exists():
        return p
    yamls = list(root.glob("*.yaml"))
    if not yamls:
        raise FileNotFoundError(f"No data.yaml (or *.yaml) found in: {root}")
    return yamls[0]


def ensure_list_names(names_field) -> List[str]:
    if isinstance(names_field, list):
        return [str(x) for x in names_field]

    if isinstance(names_field, dict):
        numeric = []
        non_numeric = []
        for k, v in names_field.items():
            try:
                numeric.append((int(k), str(v)))
            except Exception:
                non_numeric.append((str(k), str(v)))
        numeric.sort(key=lambda x: x[0])
        non_numeric.sort(key=lambda x: x[0])
        return [v for _, v in numeric] + [v for _, v in non_numeric]

    return []


# ---------------- file helpers ----------------
def transfer(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if COPY_MODE == "move":
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)


def unique_name(target_dir: Path, filename: str, tag: str) -> str:
    p = target_dir / filename
    if not p.exists():
        return filename
    stem = Path(filename).stem
    suf = Path(filename).suffix
    k = 1
    while True:
        cand = f"{stem}__{tag}{k}{suf}"
        if not (target_dir / cand).exists():
            return cand
        k += 1


def safe_unlink(p: Path):
    try:
        p.unlink()
    except FileNotFoundError:
        pass


def remap_label(src_label: Path, dst_label: Path, id_map: Dict[int, int]):
    out = []
    with open(src_label, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            old_id = int(parts[0])
            if old_id not in id_map:
                raise ValueError(f"Class id {old_id} not in mapping for {src_label}")
            parts[0] = str(id_map[old_id])
            out.append(" ".join(parts))

    dst_label.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_label, "w") as f:
        f.write("\n".join(out) + ("\n" if out else ""))


# ---------------- dataset layout helpers ----------------
def detect_source_layout(src_root: Path) -> str:
    if (src_root / "train").exists() and (
        (src_root / "train" / "images").exists() or (src_root / "train" / "labels").exists()
    ):
        return "split_first"

    if (src_root / "images").exists() and (src_root / "labels").exists():
        return "flat"

    raise FileNotFoundError(
        f"Unrecognized layout in {src_root}. Expected either (train/val/valid/test) or (images/labels)."
    )


def normalize_split_name(split_name: str) -> str:
    # normalize all validation variants to the base validation folder
    if split_name in ("val", "valid", "validation"):
        return BASE_VAL_DIRNAME
    return split_name


def base_dirs(base_root: Path, split_name: str) -> Tuple[Path, Path]:
    split_name = normalize_split_name(split_name)
    img_dir = base_root / split_name / "images"
    lbl_dir = base_root / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, lbl_dir


def collect_labels(labels_dir: Path) -> List[Path]:
    drop = {"classes.txt", "readme.txt", "readme.dataset.txt", "readme.roboflow.txt"}
    return [p for p in labels_dir.rglob("*.txt") if p.is_file() and p.name.lower() not in drop]


def normalize_stem(stem: str) -> List[str]:
    stem = stem.strip()
    out = [stem]

    for suf in [
        "_jpg", "_jpeg", "_png", "_bmp", "_webp", "_tif", "_tiff",
        "_JPG", "_JPEG", "_PNG", "_BMP", "_WEBP", "_TIF", "_TIFF"
    ]:
        if stem.endswith(suf):
            out.append(stem[:-len(suf)])

    # Roboflow patterns
    for ext in ["jpg", "png", "jpeg", "JPG", "PNG", "JPEG"]:
        token = f"_{ext}.rf."
        if token in stem:
            out.append(stem.replace(token, ".rf."))

    if ".rf." in stem:
        out.append(stem.split(".rf.")[0])

    # Unique + lower for case-insensitive matching
    uniq, seen = [], set()
    for s in out:
        key = s.lower()
        if key not in seen:
            uniq.append(key)
            seen.add(key)
    return uniq


def index_images(images_dir: Path) -> Dict[str, Path]:
    m: Dict[str, Path] = {}
    for p in images_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue
        for key in normalize_stem(p.stem):
            m.setdefault(key, p)
    return m


def find_split_dirs(src_root: Path, split_name: str) -> Tuple[Path, Path]:
    candidates = [split_name]
    if split_name in ("val", "valid", "validation"):
        candidates = ["val", "valid", "validation"]

    for c in candidates:
        sdir = src_root / c
        img_dir = sdir / "images"
        lbl_dir = sdir / "labels"
        if img_dir.exists() and lbl_dir.exists():
            return img_dir, lbl_dir

    raise FileNotFoundError(
        f"Expected {split_name}/images and {split_name}/labels (also tried {candidates}) in {src_root}"
    )


def find_image_fallback(search_root: Path, label_stem: str) -> Optional[Path]:
    wanted_keys = set(normalize_stem(label_stem))
    for p in search_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue
        for k in normalize_stem(p.stem):
            if k in wanted_keys:
                return p
    return None


# ---------------- mapping helpers ----------------
def build_name_based_id_map(base_names: List[str], src_names: List[str]) -> Tuple[Dict[int, int], List[str]]:
    new_base = list(base_names)
    name_to_id = {n: i for i, n in enumerate(new_base)}
    id_map: Dict[int, int] = {}

    for src_id, cname in enumerate(src_names):
        if cname in name_to_id:
            id_map[src_id] = name_to_id[cname]
        else:
            new_id = len(new_base)
            new_base.append(cname)
            name_to_id[cname] = new_id
            id_map[src_id] = new_id

    return id_map, new_base


# ---------------- merge core ----------------
def merge_label_list_into_base(
    label_files: List[Path],
    images_index: Dict[str, Path],
    split_name: str,
    id_map: Dict[int, int],
    tag: str,
    base_root: Path,
    src_root: Path,          # <-- added for fallback searching
) -> Tuple[int, int]:
    tgt_img_dir, tgt_lbl_dir = base_dirs(base_root, split_name)
    copied = 0
    skipped = 0

    for src_lbl in label_files:
        # IMPORTANT: index keys are lowercased
        src_img = images_index.get(src_lbl.stem.lower())

        if src_img is None:
            for k in normalize_stem(src_lbl.stem):
                src_img = images_index.get(k)
                if src_img is not None:
                    break

        # Slow fallback: search anywhere under dataset root
        if src_img is None:
            src_img = find_image_fallback(src_root, src_lbl.stem)

        if src_img is None:
            print(f"[WARN] Missing image for label: {src_lbl}")
            skipped += 1
            continue

        new_img_name = unique_name(tgt_img_dir, src_img.name, tag=tag)
        new_lbl_name = Path(new_img_name).with_suffix(".txt").name

        dst_img = tgt_img_dir / new_img_name
        if (not SKIP_EXISTING_IMAGES) or (not dst_img.exists()):
            transfer(src_img, dst_img)
        else:
            # If skipping existing image, also skip moving/deleting label to avoid data loss.
            skipped += 1
            continue

        remap_label(src_lbl, tgt_lbl_dir / new_lbl_name, id_map)

        # If we're "moving", remove the original label after successful write
        if COPY_MODE == "move":
            safe_unlink(src_lbl)

        copied += 1

    return copied, skipped


def merge_one_dataset(base_root: Path, src_root: Path, split_ratio: float, seed: int):
    rng = random.Random(seed)

    # ---- read src names ----
    src_yaml = find_yaml(src_root)
    src_data = load_yaml(src_yaml)
    src_names = ensure_list_names(src_data.get("names", []))
    if not src_names:
        src_nc = int(src_data.get("nc", 1))
        src_names = [f"{src_root.name}_cls{i}" for i in range(max(src_nc, 1))]

    # ---- read base yaml ----
    base_yaml = find_yaml(base_root)
    base_data = load_yaml(base_yaml)
    base_names = ensure_list_names(base_data.get("names", []))

    if not base_names:
        base_nc = int(base_data.get("nc", 0))
        base_names = [f"base_cls{i}" for i in range(max(base_nc, 0))]

    id_map, new_base_names = build_name_based_id_map(base_names, src_names)

    layout = detect_source_layout(src_root)
    print(f"\n=== Merging: {src_root.name} (layout={layout}) src_classes={len(src_names)} ===")

    total_copied = 0
    total_skipped = 0

    if layout == "flat":
        images_dir = src_root / "images"
        labels_dir = src_root / "labels"

        images_index = index_images(images_dir)
        labels = collect_labels(labels_dir)
        rng.shuffle(labels)

        k = int(len(labels) * split_ratio)
        to_train, to_val = labels[:k], labels[k:]

        c, s = merge_label_list_into_base(
            to_train, images_index, "train", id_map,
            tag=src_root.name, base_root=base_root, src_root=src_root
        )
        total_copied += c; total_skipped += s

        c, s = merge_label_list_into_base(
            to_val, images_index, BASE_VAL_DIRNAME, id_map,
            tag=src_root.name, base_root=base_root, src_root=src_root
        )
        total_copied += c; total_skipped += s

    else:
        # A) train -> base train
        train_img_dir, train_lbl_dir = find_split_dirs(src_root, "train")
        train_index = index_images(train_img_dir)
        train_labels = collect_labels(train_lbl_dir)

        c, s = merge_label_list_into_base(
            train_labels, train_index, "train", id_map,
            tag=src_root.name, base_root=base_root, src_root=src_root
        )
        total_copied += c; total_skipped += s

        # B) (val/valid/validation + test) -> shuffle -> split into base train/valid
        combined: List[Tuple[Path, Dict[str, Path]]] = []

        for split in ("val", "valid", "validation"):
            if (src_root / split).exists():
                v_img_dir, v_lbl_dir = find_split_dirs(src_root, split)
                v_index = index_images(v_img_dir)
                v_labels = collect_labels(v_lbl_dir)
                combined.extend([(p, v_index) for p in v_labels])
                break

        if (src_root / "test").exists():
            t_img_dir, t_lbl_dir = find_split_dirs(src_root, "test")
            t_index = index_images(t_img_dir)
            t_labels = collect_labels(t_lbl_dir)
            combined.extend([(p, t_index) for p in t_labels])

        rng.shuffle(combined)
        k = int(len(combined) * split_ratio)
        to_train = combined[:k]
        to_val = combined[k:]

        for group, split_name in [(to_train, "train"), (to_val, BASE_VAL_DIRNAME)]:
            tgt_img_dir, tgt_lbl_dir = base_dirs(base_root, split_name)

            for src_lbl, idx in group:
                src_img = idx.get(src_lbl.stem.lower())
                if src_img is None:
                    for k2 in normalize_stem(src_lbl.stem):
                        src_img = idx.get(k2)
                        if src_img is not None:
                            break

                if src_img is None:
                    src_img = find_image_fallback(src_root, src_lbl.stem)

                if src_img is None:
                    print(f"[WARN] Missing image for label: {src_lbl}")
                    total_skipped += 1
                    continue

                new_img_name = unique_name(tgt_img_dir, src_img.name, tag=src_root.name)
                new_lbl_name = Path(new_img_name).with_suffix(".txt").name

                dst_img = tgt_img_dir / new_img_name
                if (not SKIP_EXISTING_IMAGES) or (not dst_img.exists()):
                    transfer(src_img, dst_img)
                else:
                    total_skipped += 1
                    continue

                remap_label(src_lbl, tgt_lbl_dir / new_lbl_name, id_map)
                if COPY_MODE == "move":
                    safe_unlink(src_lbl)

                total_copied += 1

    # ---- update base YAML (YAML key is val:) [web:3] ----
    base_data["path"] = str(base_root)
    base_data["train"] = "train/images"
    base_data["val"] = f"{BASE_VAL_DIRNAME}/images"
    base_data["names"] = new_base_names
    base_data["nc"] = len(new_base_names)

    save_yaml(base_data, base_yaml)
    print(f"[DONE] {src_root.name}: merged={total_copied}, skipped(no-image)={total_skipped}, base_nc={len(new_base_names)}")


def main():
    base_dirs(BASE_ROOT, "train")
    base_dirs(BASE_ROOT, BASE_VAL_DIRNAME)

    for src in SOURCE_ROOTS:
        merge_one_dataset(BASE_ROOT, src, SPLIT_RATIO, SEED)

    print("\nAll merges complete.")


if __name__ == "__main__":
    main()
