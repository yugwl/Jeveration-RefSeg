import argparse
import json
import pickle
from collections import Counter
from pathlib import Path


SPLITS = {
    "refcoco": ("unc", {"val": 10834, "testA": 5657, "testB": 5095}),
    "refcoco+": ("unc", {"val": 10758, "testA": 5726, "testB": 4889}),
    "refcocog": ("umd", {"val": 4896, "test": 9602}),
}


def read_index(root, annotations_root):
    masks = {}
    for name, (protocol, expected) in SPLITS.items():
        folder = annotations_root / name
        instances = json.loads((folder / "instances.json").read_text())
        annotations = {item["id"]: item for item in instances["annotations"]}
        images = {item["id"]: item for item in instances["images"]}
        with (folder / f"refs({protocol}).p").open("rb") as handle:
            references = pickle.load(handle, encoding="latin1")
        counts = Counter()
        for ref in references:
            split = ref["split"]
            if split not in expected:
                continue
            ann = annotations[ref["ann_id"]]
            image = images[ref["image_id"]]
            if ann["image_id"] != image["id"]:
                raise ValueError(f"Inconsistent image ID for annotation {ann['id']}")
            filename = f"{image['id']:012d}.jpg"
            geometry = [filename, image["height"], image["width"], ann["segmentation"]]
            key = (image["id"], ann["id"], json.dumps(ann["segmentation"], sort_keys=True))
            sample = masks.setdefault(key, {
                "image_id": image["id"], "ann_id": ann["id"], "geometry": geometry,
                "expressions": Counter(), "example": ref["sentences"][0]["sent"],
            })
            if sample["geometry"][:3] != geometry[:3]:
                raise ValueError(f"Inconsistent image metadata for {image['id']}")
            sample["expressions"][f"{name}/{split}"] += len(ref["sentences"])
            counts[split] += len(ref["sentences"])
        if counts != expected:
            raise ValueError(f"Unexpected {name} expression counts: {counts}")

    available = {path.name for path in (root / "train2014").iterdir()}
    missing = {sample["geometry"][0] for sample in masks.values()} - available
    if missing:
        raise FileNotFoundError(f"{len(missing)} COCO images missing: {sorted(missing)[:5]}")
    return list(masks.values())


def rasterize(sample):
    from pycocotools import mask

    _, height, width, segmentation = sample["geometry"]
    if isinstance(segmentation, list):
        rle = mask.merge(mask.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation["counts"], list):
        rle = mask.frPyObjects(segmentation, height, width)
    else:
        rle = segmentation
    return mask.decode(rle).astype(bool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = read_index(args.data, args.annotations)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for sample in index:
            handle.write(json.dumps(sample) + "\n")
    tmp.replace(args.out)
    splits = {}
    for name, (_, expected) in SPLITS.items():
        for split, count in expected.items():
            key = f"{name}/{split}"
            subset = [row for row in index if row["expressions"].get(key)]
            splits[key] = {"expressions": count, "masks": len(subset),
                           "images": len({row["image_id"] for row in subset})}
    print(json.dumps({"splits": splits, "unique_masks": len(index),
                      "unique_images": len({row["image_id"] for row in index})}, indent=2))


if __name__ == "__main__":
    main()
