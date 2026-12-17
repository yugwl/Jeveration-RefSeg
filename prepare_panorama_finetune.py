import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=24576)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    with (args.source / "test.jsonl").open(encoding="utf-8") as handle:
        heldout = {json.loads(line)["image_key"] for line in handle}
    offsets = np.load(args.source / "train_group_offsets.npy", allow_pickle=False)
    groups = np.load(args.source / "train_epoch_groups.npy", allow_pickle=False)
    rng = np.random.default_rng(args.seed)
    selected = set()
    for group in rng.permutation(groups):
        selected.add(int(rng.integers(offsets[group], offsets[group + 1])))
        if len(selected) == args.samples:
            break
    if len(selected) < args.samples:
        raise ValueError("Not enough unique rows in the PANORAMA epoch sample plan")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".tmp")
    counts, keys = Counter(), set()
    empty = 0
    with (args.source / "train.jsonl").open("rb") as source, pending.open("wb") as output:
        for index, line in enumerate(source):
            if index not in selected:
                continue
            row = json.loads(line)
            if row["image_key"] in heldout or row["mask_size"] != [256, 256]:
                raise ValueError(f"Invalid PANORAMA training row {row['sid']}")
            counts[row["source"]] += 1
            keys.add(row["image_key"])
            empty += int(row["empty_target"])
            output.write(line)
    if sum(counts.values()) != args.samples:
        raise ValueError("PANORAMA manifest and epoch sample plan disagree")
    pending.replace(args.out)
    print(json.dumps({"expressions": args.samples, "images": len(keys), "empty_targets": empty,
                      "by_source": dict(sorted(counts.items())), "seed": args.seed}, indent=2))


if __name__ == "__main__":
    main()
