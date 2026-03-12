import json
from pathlib import Path

BASE = Path(r"C:\Users\ceyhu\Downloads\aa.v10i.coco-segmentation")
SPLITS = ["train", "valid", "test"]


def main():
    for split in SPLITS:
        ann_path = BASE / split / "_annotations.coco.json"
        if not ann_path.exists():
            continue
        with ann_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        cats = [c for c in data.get("categories", []) if c.get("name", "").lower() == "halisaha"]
        if not cats:
            continue
        print(f"Split: {split}")
        cat_ids = {c["id"]: c for c in cats}
        img_lookup = {im["id"]: im.get("file_name", "<unknown>") for im in data.get("images", [])}
        hits = {cid: set() for cid in cat_ids}
        for ann in data.get("annotations", []):
            cid = ann.get("category_id")
            if cid in cat_ids:
                hits[cid].add(img_lookup.get(ann.get("image_id"), "<unknown>"))
        for cid, files in hits.items():
            print(f"  cat_id {cid} ({cat_ids[cid]['name']}): {len(files)} images")
            for fname in sorted(files):
                print(f"    {fname}")


if __name__ == "__main__":
    main()
