import argparse
import json
import random
import time
from collections import defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from modeling.tatitok import TATiTok
from jeveration import config
from jeveration.tokenizer import ImageCodec
from refcoco_data import rasterize


PROMPT = "A binary segmentation mask, white foreground on a black background."
THRESHOLD = 0.5


def resize_mask(mask, size):
    return np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))


def count_pixels(pred, target):
    return [int(np.count_nonzero(pred & target)), int(np.count_nonzero(pred | target)),
            int(not pred.any())]


def score(counts, weights):
    pixels = np.asarray(counts, dtype=np.int64)
    intersection, union, empty = pixels.T
    iou = np.divide(intersection, union, out=np.ones(len(union)), where=union != 0)
    total_union = union @ weights
    return {
        "mIoU": float(np.average(iou, weights=weights)),
        "cIoU": float((intersection @ weights) / total_union) if total_union else 1.0,
        "empty_masks": int(empty @ weights),
        "P@0.5": float(np.average(iou >= 0.5, weights=weights)),
        "P@0.7": float(np.average(iou >= 0.7, weights=weights)),
        "P@0.9": float(np.average(iou >= 0.9, weights=weights)),
        "masks": len(counts),
    }


def summarize(rows, weights):
    return {metric: score([row["scores"][metric] for row in rows], weights)
            for metric in rows[0]["scores"]}


def preview(sample, target, low, high, data):
    with Image.open(data / "train2014" / sample["geometry"][0]) as image:
        if image.size != target.shape[::-1]:
            raise ValueError(f"COCO image shape differs from annotations: {sample['image_id']}")
        photo = image.convert("RGB")
    panel = Image.new("RGB", (768, 226), "white")
    draw = ImageDraw.Draw(panel)
    for index, (title, value) in enumerate([
        ("COCO image", photo), ("GT", Image.fromarray(target)),
        ("TA-TiTok 256", Image.fromarray(low)), ("Jeveration 512", Image.fromarray(high)),
    ]):
        value.thumbnail((188, 188), Image.Resampling.NEAREST)
        x = index * 192
        panel.paste(value.convert("RGB"), (x, 20))
        draw.text((x, 2), title, fill="black")
    draw.text((0, 210), f"COCO {sample['image_id']}  |  {sample['example'][:100]}", fill="black")
    return panel


def load_codec(weights, device):
    folder = weights / "tatitok"
    cfg = json.loads((folder / "config.json").read_text())
    with torch.device("meta"):
        encoder = TATiTok(cfg)
    encoder.load_state_dict(load_file(folder / "model.safetensors"), strict=True, assign=True)
    encoder = encoder.float().to(device).eval()
    codec = ImageCodec(tatitok=str(folder), clip=str(weights / "clip")).to(device)
    codec.load_decoder(weights / "jeveration" / "decoder512.pt")
    if not torch.equal(encoder.quantize.embedding.weight, codec.codebook):
        raise ValueError("The TA-TiTok and Jeveration codebooks differ")
    return encoder, codec, cfg["dataset"]["preprocessing"]["crop_size"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-fraction", type=float, default=0.25)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
        torch.backends.cudnn.allow_tf32 = True
    samples = [json.loads(line) for line in args.index.read_text().splitlines()]
    if args.limit is not None:
        samples = random.Random(42).sample(samples, min(args.limit, len(samples)))
    if not samples:
        raise ValueError("Empty dataset index")
    args.out.mkdir(parents=True, exist_ok=False)
    encoder, codec, side = load_codec(args.weights, device)
    guidance = codec.text_guidance([PROMPT]).float()
    previews = set(random.Random(0).sample(range(len(samples)), min(10, len(samples))))
    panels = []
    records = []
    tokens = []
    started = time.monotonic()
    print(f"Evaluating {len(samples):,} masks on {device}, batch size {args.batch_size}", flush=True)
    for batch_index, batch in enumerate(batched(samples, args.batch_size), start=1):
        targets = [rasterize(sample) for sample in batch]
        masks_256 = np.stack([resize_mask(mask, (side, side)) for mask in targets])
        rgb = torch.from_numpy(masks_256).to(device=device, dtype=torch.float32)
        rgb = rgb[:, None].expand(-1, 3, -1, -1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, result = encoder.encode(rgb)
            codes = result["min_encoding_indices"]
            code_vectors = codec.codebook[codes[:, 0]].permute(0, 2, 1).unsqueeze(2)
            text = guidance.expand(len(batch), -1, -1)
            rgb_256 = encoder.decode_tokens(codes, text)
            rgb_512 = codec.decoder(code_vectors, text)
        if codes.shape != (len(batch), 1, config.NUM_CODES):
            raise ValueError(f"Unexpected code shape: {codes.shape}")
        ids = codes[:, 0].cpu().numpy()
        if ids.min() < 0 or ids.max() >= config.CODEBOOK_SIZE:
            raise ValueError("Code index out of bounds")
        tokens.append(ids.astype(np.uint16))
        pred_256 = (rgb_256.float().clamp(0, 1).mean(dim=1) >= THRESHOLD).cpu().numpy()
        pred_512 = (rgb_512.float().clamp(0, 1).mean(dim=1) >= THRESHOLD).cpu().numpy()

        for sample, target, input_256, low, high in zip(batch, targets, masks_256, pred_256, pred_512, strict=True):
            size = target.shape[::-1]
            model_256 = resize_mask(low, size)
            model_512 = resize_mask(high, size)
            resize_only = resize_mask(input_256, size)
            if len(records) in previews:
                panels.append(preview(sample, target, model_256, model_512, args.data))
            records.append({
                "image_id": sample["image_id"], "ann_id": sample["ann_id"],
                "expressions": sample["expressions"], "gt_area_fraction": float(target.mean()),
                "scores": {"resize_only": count_pixels(resize_only, target),
                           "tatitok_256": count_pixels(model_256, target),
                           "jeveration_512": count_pixels(model_512, target)},
            })
        if batch_index == 1 or batch_index % 25 == 0 or len(records) == len(samples):
            print(f"{len(records):,}/{len(samples):,} masks in {time.monotonic() - started:.1f} s", flush=True)

    by_split = defaultdict(list)
    for row in records:
        for split in row["expressions"]:
            by_split[split].append(row)
    summary = {
        "masks": len(records), "batch_size": args.batch_size, "threshold": THRESHOLD,
        "prompt": PROMPT, "limit": args.limit, "codebook_size": config.CODEBOOK_SIZE,
        "tokens_per_mask": config.NUM_CODES, "elapsed_s": time.monotonic() - started,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "distinct_codes": int(len(np.unique(np.concatenate(tokens)))),
        "splits": {name: {
            "expressions": sum(row["expressions"][name] for row in rows),
            "unique_masks": summarize(rows, np.ones(len(rows), dtype=np.int64)),
            "expression_weighted": summarize(rows, np.array([row["expressions"][name] for row in rows])),
        } for name, rows in sorted(by_split.items())},
        "gt_area_buckets": {},
    }
    for label, lo, hi in [("lt1pct", 0, 0.01), ("1to5pct", 0.01, 0.05),
                          ("5to20pct", 0.05, 0.20), ("gte20pct", 0.20, 1.01)]:
        rows = [row for row in records if lo <= row["gt_area_fraction"] < hi]
        if rows:
            summary["gt_area_buckets"][label] = summarize(rows, np.ones(len(rows), dtype=np.int64))
    with (args.out / "per_mask.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")
    np.save(args.out / "mask_codes.npy", np.concatenate(tokens))
    sheet = Image.new("RGB", (panels[0].width, panels[0].height * len(panels)), "white")
    for index, panel in enumerate(panels):
        sheet.paste(panel, (0, index * panel.height))
    sheet.save(args.out / "reconstructions.jpg", quality=91)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
