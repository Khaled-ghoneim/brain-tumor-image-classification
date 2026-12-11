"""Create a privacy-conscious inventory of the local image dataset.

Run from the repository root with ``python -m src.data_audit``. The manifest
records relative file paths and content hashes, but no image pixels or EXIF
metadata. Source and patient groups are left unknown because the local folder
does not reliably identify them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Dataset"


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FOLDER_LABELS = {
    "healthy": "Healthy",
    "tumor": "Tumor",
}
MRI_CANDIDATE_PREFIXES = ("glioma", "meningioma", "pituitary", "tumor")
COLLECTION_SOURCE = (
    "Kaggle: murtozalikhon/brain-tumor-multimodal-image-ct-and-mri; "
    "collection-level attribution only"
)
FIELDS = (
    "stable_id",
    "duplicate_group_id",
    "relative_path",
    "sha256",
    "modality",
    "label",
    "candidate_subtype",
    "source_group",
    "patient_group",
    "width",
    "height",
    "format",
    "color_mode",
    "annotation_status",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_subtype(path: Path, modality: str, label: str) -> str:
    if modality != "MRI" or label != "Tumor":
        return ""
    stem = path.stem.lower()
    for prefix in MRI_CANDIDATE_PREFIXES:
        if stem.startswith(prefix):
            return prefix
    return "unrecognized_filename"


def _image_paths(data_root: Path) -> list[Path]:
    return sorted(
        path
        for path in data_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_manifest(data_root: Path = DATA_ROOT) -> tuple[list[dict[str, str]], Counter]:
    rows: list[dict[str, str]] = []
    summary: Counter = Counter()

    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_root}")

    for path in _image_paths(data_root):
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        parts = path.relative_to(data_root).parts
        folder_label = FOLDER_LABELS.get(path.parent.name.lower())
        if len(parts) < 3 or folder_label is None:
            summary["unclassified_files"] += 1
            label = "unknown"
            modality = "unknown"
        else:
            label = folder_label
            modality = "CT" if "ct" in parts[0].lower() else (
                "MRI" if "mri" in parts[0].lower() else "unknown"
            )

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format or path.suffix.lstrip(".").upper()
            color_mode = image.mode

        content_hash = _sha256_file(path)
        stable_id = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()
        row = {
            "stable_id": stable_id,
            "duplicate_group_id": "",
            "relative_path": relative_path,
            "sha256": content_hash,
            "modality": modality,
            "label": label,
            "candidate_subtype": _candidate_subtype(path, modality, label),
            "source_group": COLLECTION_SOURCE,
            "patient_group": "unknown",
            "width": str(width),
            "height": str(height),
            "format": image_format,
            "color_mode": color_mode,
            "annotation_status": "no_mask_file_identified",
        }
        rows.append(row)
        summary[f"{modality}/{label}"] += 1
        summary[f"format/{image_format}"] += 1
        summary[f"mode/{color_mode}"] += 1
        summary[f"dimension/{width}x{height}"] += 1

    hash_counts = Counter(row["sha256"] for row in rows)
    duplicate_hashes = {content_hash for content_hash, count in hash_counts.items() if count > 1}
    for row in rows:
        if row["sha256"] in duplicate_hashes:
            row["duplicate_group_id"] = f"exact-{row['sha256']}"
    summary["exact_duplicate_groups"] = len(duplicate_hashes)
    summary["exact_duplicate_extra_files"] = sum(
        count - 1 for count in hash_counts.values() if count > 1
    )

    return rows, summary


def write_manifest(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "data_manifest.csv",
        help="CSV path (default: docs/data_manifest.csv)",
    )
    args = parser.parse_args()

    rows, summary = build_manifest()
    write_manifest(rows, args.output)
    print(f"Wrote {len(rows)} image records to {args.output}")
    for key, count in sorted(summary.items()):
        if not key.startswith(("format/", "mode/", "dimension/")):
            print(f"{key}: {count}")
    print(f"formats: {dict((k.removeprefix('format/'), v) for k, v in summary.items() if k.startswith('format/'))}")
    print(f"color_modes: {dict((k.removeprefix('mode/'), v) for k, v in summary.items() if k.startswith('mode/'))}")


if __name__ == "__main__":
    main()
