"""Remove YOLO label lines with class ids > 2 (keep only 0,1,2).
Usage:
    python clean_bad_labels.py

It scans dataset_yolo/labels/{train,val,test} under the project root.
"""
from pathlib import Path

MAX_CLASS_ID = 2
LABEL_DIRS = [
    Path("dataset_yolo/labels/train"),
    Path("dataset_yolo/labels/val"),
    Path("dataset_yolo/labels/test"),
]


def clean_labels():
    removed = 0
    files_changed = 0
    for lbl_dir in LABEL_DIRS:
        if not lbl_dir.exists():
            continue
        for txt in lbl_dir.glob("*.txt"):
            lines = [ln for ln in txt.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            kept = []
            for ln in lines:
                parts = ln.split()
                try:
                    cid = int(parts[0])
                except Exception:
                    # skip malformed line
                    continue
                if cid <= MAX_CLASS_ID:
                    kept.append(ln)
            if len(kept) != len(lines):
                txt.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
                removed += len(lines) - len(kept)
                files_changed += 1
                print(f"Cleaned {txt} (removed {len(lines) - len(kept)} lines)")
    print(f"Done. Files changed: {files_changed}, lines removed: {removed}")


def main():
    clean_labels()


if __name__ == "__main__":
    main()
