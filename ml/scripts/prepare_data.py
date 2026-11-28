"""Phase 0 data preparation. Run from the ml/ folder:

    python -m scripts.prepare_data

Creates (in data/processed/):
  uieb_split.json   fixed train/val/test split of the 890 UIEB pairs (seed 42: 720/80/90)
  euvp_pairs.json   matched input/target pairs from the three EUVP paired subsets
  urpc2020.yaml     Ultralytics dataset file pointing at THIS machine's URPC2020 copy
Paths inside the JSON files are relative to the data/raw folder, so the same files work on Colab.
Safe to re-run; the UIEB split is deterministic.
"""
import json
import random
from collections import Counter

import yaml

from hydrolens_ml import paths

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def rel(p):
    return p.relative_to(paths.RAW_DIR).as_posix()


def prepare_uieb(seed: int = 42) -> dict:
    names = sorted(p.name for p in paths.UIEB_RAW.iterdir() if p.suffix.lower() in IMG_EXT)
    missing = [n for n in names if not (paths.UIEB_REF / n).exists()]
    if missing:
        raise SystemExit(f"UIEB: {len(missing)} raw images have no reference, e.g. {missing[:3]}")
    random.Random(seed).shuffle(names)
    split = {"train": names[:720], "val": names[720:800], "test": names[800:]}
    out = {
        k: [{"input": rel(paths.UIEB_RAW / n), "target": rel(paths.UIEB_REF / n)} for n in sorted(v)]
        for k, v in split.items()
    }
    paths.UIEB_SPLIT_FILE.write_text(json.dumps({"seed": seed, **out}, indent=1))
    return {k: len(v) for k, v in out.items()}


def prepare_euvp() -> dict:
    pairs, counts = [], {}
    for subset in sorted(d for d in paths.EUVP_PAIRED.iterdir() if d.is_dir()):
        a_dir, b_dir = subset / "trainA", subset / "trainB"
        n = 0
        for a in sorted(a_dir.iterdir()):
            b = b_dir / a.name
            if a.suffix.lower() in IMG_EXT and b.exists():
                pairs.append({"input": rel(a), "target": rel(b), "subset": subset.name})
                n += 1
        counts[subset.name] = n
    paths.EUVP_PAIRS_FILE.write_text(json.dumps({"train": pairs}, indent=1))
    return counts


def prepare_urpc() -> dict:
    stats = {}
    class_counts = Counter()
    for split in ("train", "valid", "test"):
        imgs = [p for p in (paths.URPC_DIR / split / "images").iterdir() if p.suffix.lower() in IMG_EXT]
        labels_dir = paths.URPC_DIR / split / "labels"
        missing = [p.name for p in imgs if not (labels_dir / f"{p.stem}.txt").exists()]
        if missing:
            raise SystemExit(f"URPC2020/{split}: {len(missing)} images without labels, e.g. {missing[:3]}")
        for lbl in labels_dir.glob("*.txt"):
            for line in lbl.read_text().split("\n"):
                if line.strip():
                    cls = int(line.split()[0])
                    if not 0 <= cls < 4:
                        raise SystemExit(f"URPC2020: bad class id {cls} in {lbl}")
                    class_counts[cls] += 1
        stats[split] = len(imgs)
    cfg = {
        "path": paths.URPC_DIR.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 4,
        "names": list(paths.SPECIES),
    }
    paths.URPC_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))
    stats["boxes_per_class"] = {paths.SPECIES[k]: v for k, v in sorted(class_counts.items())}
    return stats


def main():
    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("Data root:", paths.DATA_DIR)
    print("UIEB  split:", prepare_uieb())
    print("EUVP  pairs:", prepare_euvp())
    print("URPC  stats:", prepare_urpc())
    print("Wrote:", *(p.name for p in sorted(paths.PROCESSED_DIR.iterdir())))


if __name__ == "__main__":
    main()
