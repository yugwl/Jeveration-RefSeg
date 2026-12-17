import argparse
import json
import time
from collections import defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from eval_mask_codec import PROMPT, THRESHOLD, count_pixels, resize_mask, score
from jeveration import config
from jeveration.tokenizer import ImageCodec
from refcoco_data import rasterize


def load_rows(index, previous):
    with index.open(encoding="utf-8") as inputs, previous.open(encoding="utf-8") as scores:
        rows = [(json.loads(sample), json.loads(record)) for sample, record in zip(inputs, scores, strict=True)]
    identity = ("image_id", "ann_id", "expressions")
    if not rows or any(any(sample[key] != record[key] for key in identity) for sample, record in rows):
        raise ValueError("Dataset index and previous scores do not identify the same masks in the same order")
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    rows = load_rows(args.index, args.previous / "per_mask.jsonl")
    codes = np.load(args.previous / "mask_codes.npy", allow_pickle=False)
    if codes.shape != (len(rows), config.NUM_CODES) or codes.dtype != np.uint16:
        raise ValueError("Saved token array does not match the evaluation index")
    if int(codes.max()) >= config.CODEBOOK_SIZE:
        raise ValueError("Saved token ID is outside the Codebook")
    rows = rows[:args.limit]
    codes = codes[:len(rows)]

    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.20, device)
    torch.backends.cudnn.allow_tf32 = True
    codec = ImageCodec(tatitok=str(args.weights / "tatitok"), clip=str(args.weights / "clip")).to(device)
    codec.load_decoder(args.weights / "jeveration" / "decoder512.pt")
    guidance = codec.text_guidance([PROMPT]).float()
    size = (config.IMAGE_SIZE, config.IMAGE_SIZE)

    records = []
    native_matches = 0
    started = time.monotonic()
    print(f"Scoring {len(rows):,} masks at {size[0]} x {size[1]}", flush=True)
    for batch_index, batch in enumerate(batched(zip(rows, codes, strict=True), args.batch_size), start=1):
        ids = torch.as_tensor(np.stack([ids for _, ids in batch]), device=device, dtype=torch.long)
        vectors = codec.codebook[ids].permute(0, 2, 1).unsqueeze(2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rgb = codec.decoder(vectors, guidance.expand(len(batch), -1, -1))
        predictions = (rgb.float().clamp(0, 1).mean(dim=1) >= THRESHOLD).cpu().numpy()
        for ((sample, previous), _), pred in zip(batch, predictions, strict=True):
            target = rasterize(sample)
            target_512 = resize_mask(target, size)
            counts = count_pixels(pred, target_512)
            native_counts = count_pixels(resize_mask(pred, target.shape[::-1]), target)
            native_matches += native_counts == previous["scores"]["jeveration_512"]
            records.append({
                "image_id": sample["image_id"], "ann_id": sample["ann_id"],
                "expressions": sample["expressions"], "intersection": counts[0],
                "union": counts[1], "empty_mask": bool(counts[2]),
            })
        if batch_index == 1 or batch_index % 25 == 0 or len(records) == len(rows):
            print(f"{len(records):,}/{len(rows):,} masks in {time.monotonic() - started:.1f} s", flush=True)

    counts = [(row["intersection"], row["union"], row["empty_mask"]) for row in records]
    by_split = defaultdict(list)
    for row, counts_row in zip(records, counts, strict=True):
        for name, weight in row["expressions"].items():
            by_split[name].append((counts_row, weight))
    splits = {}
    for name, split_rows in sorted(by_split.items()):
        pixels, weights = zip(*split_rows, strict=True)
        splits[name] = {
            "expressions": sum(weights),
            "unique_masks": score(pixels, np.ones(len(pixels), dtype=np.int64)),
            "expression_weighted": score(pixels, np.array(weights, dtype=np.int64)),
        }
    summary = {
        "resolution": list(size), "gt_resize": "nearest", "threshold": THRESHOLD, "prompt": PROMPT,
        "tokens_per_mask": config.NUM_CODES, "unique_masks": score(counts, np.ones(len(counts), dtype=np.int64)),
        "native_count_matches": native_matches, "batch_size": args.batch_size,
        "elapsed_s": time.monotonic() - started, "splits": splits,
    }
    with (args.out / "per_mask.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Native-grid scores match the previous run for {native_matches:,}/{len(records):,} masks", flush=True)


if __name__ == "__main__":
    main()
