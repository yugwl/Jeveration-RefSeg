import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from train_refseg import Evaluator, ReferringModel, configure_trainable, make_loader, write_json


def load_model(weights, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, mmap=True, weights_only=True, map_location="cpu")
    model = ReferringModel(weights, device)
    lora, head = configure_trainable(model.generator)
    trainable = {**lora, **head}
    if checkpoint["trainable"].keys() != trainable.keys():
        raise ValueError("Checkpoint trainable parameter names differ")
    with torch.no_grad():
        for name, tensor in trainable.items():
            value = checkpoint["trainable"][name]
            if value.shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {name}")
            tensor.copy_(value)
    model.eval().requires_grad_(False)
    return model, checkpoint["image_size"], checkpoint["step"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", action="append", choices=("refcoco/testA", "refcoco/testB", "refcoco+/testA",
                                                             "refcoco+/testB", "refcocog/test"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    by_split = defaultdict(list)
    with args.manifest.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if not row["split"].endswith("/val"):
                by_split[row["split"]].append(row)
    expected = {"refcoco/testA", "refcoco/testB", "refcoco+/testA", "refcoco+/testB", "refcocog/test"}
    if set(by_split) != expected:
        raise ValueError("Missing an official RefCOCO-family test split")
    if args.split:
        by_split = {name: rows for name, rows in by_split.items() if name in args.split}

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(0.50, device)
    torch.set_num_threads(2)
    model, image_size, checkpoint_step = load_model(args.weights, args.checkpoint, device)

    evaluator = None
    results = {}
    for name, rows in by_split.items():
        output = args.out / (name.replace("/", "_") + ".json")
        if output.is_file():
            prior = json.loads(output.read_text(encoding="utf-8"))
            if prior["checkpoint_step"] != checkpoint_step or prior["total_expressions"] != len(rows):
                raise ValueError(f"Existing result for {name} comes from a different checkpoint or split")
            results[name] = prior
            continue
        print(f"Evaluating {name} with {len(rows)} expressions at step {checkpoint_step}", flush=True)
        if evaluator is None:
            evaluator = Evaluator(args.weights, device, rows, [], image_size, args.batch, args.workers, False)
        else:
            evaluator.rows = rows
            evaluator.loader = make_loader(rows, image_size, 512, args.batch, args.workers)
        metrics = evaluator.evaluate(model)
        metrics.pop("by_split", None)
        metrics["split"] = name
        metrics["checkpoint_step"] = checkpoint_step
        metrics["grid"] = [512, 512]
        write_json(output, metrics)
        results[name] = metrics
        print(json.dumps(metrics), flush=True)

    write_json(args.out / "complete.json", {"checkpoint_step": checkpoint_step, "splits": results,
                                            "mean_test_split_cIoU": sum(score["cIoU"] for score in results.values()) / len(results),
                                            "mean_test_split_mIoU": sum(score["mIoU"] for score in results.values()) / len(results)})


if __name__ == "__main__":
    main()
