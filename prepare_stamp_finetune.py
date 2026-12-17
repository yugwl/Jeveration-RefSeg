import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from pycocotools import mask

from refcoco_data import SPLITS


MASK_NAME = re.compile(r"(\d+)_(\d+)_[0-9a-f-]+\.png")


def ref_mask(segmentation, height, width):
    if isinstance(segmentation, list) and isinstance(segmentation[0], list):
        return mask.merge(mask.frPyObjects(segmentation, height, width))
    if isinstance(segmentation, list):
        return mask.merge(segmentation)
    if isinstance(segmentation["counts"], list):
        return mask.frPyObjects(segmentation, height, width)
    return segmentation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = args.data.resolve()
    names = {name: protocol for name, (protocol, _) in SPLITS.items()}
    names["refclef"] = "unc"
    refs = {}
    excluded = {"coco": set(), "refclef": set()}
    for name, partition in names.items():
        with (data / "refer_seg" / name / f"refs({partition}).p").open("rb") as source:
            refs[name] = pickle.load(source, encoding="latin1")
        heldout = excluded["refclef" if name == "refclef" else "coco"]
        heldout.update(ref["image_id"] for ref in refs[name] if ref["split"] != "train")

    stats = {}
    dedup = set()
    train_images = set()
    eval_images = set()
    image_root = data / "refer_seg" / "images"
    coco_dir = image_root / "coco_2014" / "train2014"
    clef_dir = image_root / "saiapr_tc-12"
    available = {
        "coco": {path.name for path in coco_dir.iterdir()},
        "refclef": {str(path.relative_to(clef_dir)) for path in clef_dir.glob("*/images/*.jpg")},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as train_file, \
         (args.out / "refcoco_eval.jsonl").open("w", encoding="utf-8") as eval_file:
        for name in names:
            source = data / "refer_seg" / name
            namespace = "refclef" if name == "refclef" else "coco"
            images_dir = clef_dir if name == "refclef" else coco_dir
            original = json.loads((source / "instances.json").read_bytes())
            images = {image["id"]: image for image in original["images"]}
            instances = {ann["id"]: ann for ann in original["annotations"]}
            del original
            with ZipFile(data / "archives" / "json_refcoco.zip") as archive:
                with archive.open(f"{name}_formatted_all_sentences_doubled_mp.json") as handle:
                    official_rows = json.load(handle)
            multiplicity = Counter()
            for row in official_rows:
                image_id, ref_id = map(int, MASK_NAME.fullmatch(Path(row["masks"][0]).name).groups())
                multiplicity[(image_id, ref_id)] += 1
            total_manifest = len(official_rows)
            del official_rows
            matched = 0
            counts = Counter()
            targets = {}
            for ref in refs[name]:
                image_id, ref_id, ann_id = ref["image_id"], ref["ref_id"], ref["ann_id"]
                split = ref["split"]
                sentences = ref["sentences"]
                stamps = multiplicity.get((image_id, ref_id), 0)
                matched += stamps
                if stamps and stamps != 2 * len(sentences):
                    raise ValueError(f"{name} STAMP expression multiplicity differs for ref {ref_id}")
                if split != "train":
                    counts["stamp_nontrain_rows"] += stamps
                    if name not in SPLITS or split not in SPLITS[name][1]:
                        continue
                elif not stamps:
                    raise ValueError(f"{name} training ref {ref_id} missing from STAMP")
                elif image_id in excluded[namespace]:
                    counts["heldout_image_expressions"] += len(sentences)
                    continue
                image_key = f"{namespace}:{image_id}"
                if ann_id not in targets:
                    image, annotation = images[image_id], instances[ann_id]
                    if annotation["image_id"] != image_id:
                        raise ValueError(f"Inconsistent image for {name} annotation {ann_id}")
                    image_path = images_dir / image["file_name"]
                    if image["file_name"] not in available[namespace]:
                        raise FileNotFoundError(image_path)
                    rle = ref_mask(annotation["segmentation"], image["height"], image["width"])
                    encoded = rle["counts"]
                    size = list(rle["size"])
                    if size != [image["height"], image["width"]]:
                        raise ValueError(f"Inconsistent mask dimensions for {name} annotation {ann_id}")
                    targets[ann_id] = (str(image_path), size, encoded.decode("ascii")
                                       if isinstance(encoded, bytes) else encoded)
                image_path, size, encoded = targets[ann_id]
                for sentence in sentences:
                    expression = sentence["sent"]
                    if split == "train":
                        key = (image_key, ann_id, size[0], size[1], encoded,
                               " ".join(expression.casefold().split()))
                        if key in dedup:
                            counts["duplicate_expressions"] += 1
                            continue
                        dedup.add(key)
                        train_images.add(image_key)
                    else:
                        eval_images.add(image_key)
                    counts[split] += 1
                    row = {"sid": f"{name}:{ref_id}:{sentence['sent_id']}", "image_key": image_key,
                           "image_path": image_path, "ann_id": ann_id, "expression": expression,
                           "mask_size": size, "mask_counts": encoded, "split": f"{name}/{split}"}
                    handle = train_file if split == "train" else eval_file
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            if matched != total_manifest:
                raise ValueError(f"{name} has unmatched STAMP rows")
            if name in SPLITS and any(counts[split] != count for split, count in SPLITS[name][1].items()):
                raise ValueError(f"{name} official evaluation counts changed")
            stats[name] = {"stamp_rows": total_manifest, **counts}
            print(name, stats[name], flush=True)
    if train_images & eval_images:
        raise ValueError("Training and evaluation image sets overlap")
    summary = {"sources": stats, "train_rows": sum(stat["train"] for stat in stats.values()),
               "train_images": len(train_images), "eval_images": len(eval_images),
               "overlap": len(train_images & eval_images)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
