import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco_mask
from torch.utils.data import Dataset

from eval_mask_codec import resize_mask
from refcoco_data import rasterize


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def load_refcoco_eval(index_path, refs_path, image_dir):
    samples = read_jsonl(index_path)
    geometry = {(row["image_id"], row["ann_id"]): row["geometry"] for row in samples
                if any(name.startswith("refcoco/") for name in row["expressions"])}
    with refs_path.open("rb") as handle:
        references = pickle.load(handle, encoding="latin1")
    by_split = defaultdict(list)
    for ref in references:
        split = ref["split"]
        if split not in ("val", "testA", "testB"):
            continue
        image_id, ann_id = ref["image_id"], ref["ann_id"]
        shape = geometry[(image_id, ann_id)]
        for sentence in ref["sentences"]:
            by_split[split].append({
                "sid": f"refcoco:{ann_id}:{sentence['sent_id']}",
                "image_key": f"coco:{image_id}", "ann_id": ann_id,
                "image_path": str(image_dir / shape[0]),
                "expression": sentence["sent"], "geometry": shape,
            })
    expected = {"val": 10834, "testA": 5657, "testB": 5095}
    if {key: len(rows) for key, rows in by_split.items()} != expected:
        raise ValueError("RefCOCO UNC expression counts changed")
    return by_split, {f"coco:{row['image_id']}" for row in samples}


def target_mask(row):
    if "geometry" in row:
        return rasterize(row)
    rle = {"size": row["mask_size"], "counts": row["mask_counts"].encode("ascii")}
    return coco_mask.decode(rle).astype(bool)


def load_stamp_eval(path):
    rows = read_jsonl(path)
    by_split = defaultdict(list)
    for row in rows:
        if row["split"].endswith("/val"):
            by_split[row["split"]].append(row)
    if set(by_split) != {"refcoco/val", "refcoco+/val", "refcocog/val"}:
        raise ValueError("Missing a RefCOCO-family validation split")
    return by_split, {row["image_key"] for row in rows}


def paired_rows(rows, pairs, seed):
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_key"]].append(row)
    candidates = [group for group in by_image.values() if len(group) >= 2]
    random.Random(seed).shuffle(candidates)
    chosen = []
    for group in candidates:
        for first, second in zip(group, group[1:]):
            if first["expression"].strip().casefold() == second["expression"].strip().casefold():
                continue
            a, b = [target_mask(row) for row in (first, second)]
            union = np.count_nonzero(a | b)
            if union and np.count_nonzero(a & b) / union < 0.25:
                chosen.extend((first, second))
                break
        if len(chosen) == pairs * 2:
            return chosen
    raise ValueError(f"Could only find {len(chosen) // 2} distinct-target pairs, need {pairs}")


class ReferringDataset(Dataset):
    def __init__(self, rows, image_size, mask_size, panorama=False, token_mask_size=None):
        self.rows, self.image_size, self.mask_size = rows, image_size, mask_size
        self.panorama = panorama
        self.token_mask_size = token_mask_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        native_target = target_mask(row)
        with Image.open(row["image_path"]) as source:
            stored_size = (256, 256) if self.panorama else source.size
            if stored_size != native_target.shape[::-1]:
                raise ValueError(f"Image and target geometry differ for {row['sid']}")
            image = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        target = resize_mask(native_target, (self.mask_size, self.mask_size))
        item = torch.from_numpy(np.array(image)), row["expression"], torch.from_numpy(target.copy())
        if self.token_mask_size is None:
            return item
        token_target = resize_mask(native_target, (self.token_mask_size, self.token_mask_size))
        return (*item, torch.from_numpy(token_target.copy()))
