import argparse
import gc
import json
import mmap
import random
import statistics
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from train_refseg import ReferringModel, configure_trainable, encode_mask, load_mask_encoder, write_json
from refseg_finetune_data import ReferringDataset


EFFECTIVE_BATCH = 16
BATCH_ORDER = (2, 4, 8, 16, 8, 4, 2)
GIB = 2**30


def choose_samples(path, count):
    rng = random.Random(42)
    rows = []
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as manifest:
        for fraction in (0.12, 0.40, 0.66, 0.90):
            manifest.seek(int(len(manifest) * fraction))
            manifest.readline()
            pool = [json.loads(row) for row in islice(iter(manifest.readline, b""), 384)]
            rows.extend(rng.sample(pool, count // 4))
    rng.shuffle(rows)
    return rows


def prepare_batches(path, count, mask_size):
    rows = choose_samples(path, count * EFFECTIVE_BATCH)
    dataset = ReferringDataset(rows, image_size=512, mask_size=mask_size)
    batches = []
    for start in range(0, len(rows), EFFECTIVE_BATCH):
        images, expressions, masks = zip(*(dataset[index] for index in range(start, start + EFFECTIVE_BATCH)))
        batches.append((torch.stack(images).pin_memory(), expressions, torch.stack(masks).pin_memory()))
    return batches


def make_optimizer(lora, head):
    return torch.optim.AdamW(
        [{"params": list(lora.values()), "lr": 1e-5}, {"params": list(head.values()), "lr": 5e-5}],
        weight_decay=0.01,
        fused=True,
    )


def run_trial(model, encoder, lora, head, starting_weights, batches, microbatch, warmup, device):
    trainable = {**lora, **head}
    with torch.no_grad():
        for name, param in trainable.items():
            param.copy_(starting_weights[name])
    torch.manual_seed(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    optimizer = make_optimizer(lora, head)
    accumulation = EFFECTIVE_BATCH // microbatch
    times = []
    for index, (images, expressions, masks) in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for offset in range(0, EFFECTIVE_BATCH, microbatch):
            stop = offset + microbatch
            target_ids = encode_mask(encoder, masks[offset:stop], device)
            logits = model(images[offset:stop].to(device, non_blocking=True), expressions[offset:stop])
            loss = F.cross_entropy(logits.float().transpose(1, 2), target_ids)
            (loss / accumulation).backward()
        torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if index >= warmup:
            times.append(time.perf_counter() - start)
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--microbatches", type=int, nargs="+", default=BATCH_ORDER)
    parser.add_argument("--reserve-gib", type=float, default=3)
    args = parser.parse_args()
    if any(batch < 1 or EFFECTIVE_BATCH % batch for batch in args.microbatches):
        parser.error("Every microbatch must divide the effective batch")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    capacity = min(29 * GIB, free_bytes - int(args.reserve_gib * GIB))
    if capacity < 24 * GIB:
        raise RuntimeError(f"Selected GPU has only {free_bytes / GIB:.2f} GiB free for the benchmark")
    torch.cuda.set_per_process_memory_fraction(capacity / total_bytes, device)
    model = ReferringModel(args.weights, device)
    lora, head = configure_trainable(model.generator)
    model.train()
    encoder, mask_size = load_mask_encoder(args.weights, device)
    checkpoint = torch.load(args.snapshot, mmap=True, map_location="cpu", weights_only=True)
    starting_weights = checkpoint["trainable"]
    if starting_weights.keys() != {**lora, **head}.keys():
        raise ValueError("Checkpoint parameter names differ from the benchmark model")
    batches = prepare_batches(args.manifest, args.warmup + args.steps, mask_size)
    metadata = {
        "checkpoint_step": checkpoint["step"],
        "effective_batch": EFFECTIVE_BATCH,
        "initial_available_gib": free_bytes / GIB,
        "allocator_cap_gib": capacity / GIB,
        "persistent_model_encoder_gib": torch.cuda.memory_allocated(device) / GIB,
        "timed_updates_per_trial": args.steps,
        "warmup_updates_per_trial": args.warmup,
        "timing_includes": "host-to-device copy, mask encoding, forward, backward, gradient clipping, optimizer update",
        "timing_excludes": "image decode/resize staged in CPU RAM, validation decoder, disk checkpoint writes",
    }
    print(json.dumps(metadata), flush=True)
    oom = set()
    results = defaultdict(list)
    for microbatch in args.microbatches:
        if microbatch in oom:
            continue
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.mem_get_info(device)[0] / GIB
        print(f"Testing microbatch {microbatch}, accumulation {EFFECTIVE_BATCH // microbatch}", flush=True)
        record = {"microbatch": microbatch, "accumulation": EFFECTIVE_BATCH // microbatch,
                  "gpu_free_before_gib": before}
        try:
            record["seconds_per_update"] = run_trial(model, encoder, lora, head, starting_weights, batches,
                                                     microbatch, args.warmup, device)
            record["status"] = "ok"
        except torch.OutOfMemoryError as error:
            record["status"] = "oom"
            record["reason"] = str(error).splitlines()[0]
            oom.add(microbatch)
        record["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / GIB
        record["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / GIB
        results[microbatch].append(record)
        print(json.dumps(record), flush=True)
        for param in (*lora.values(), *head.values()):
            param.grad = None
        gc.collect()
        torch.cuda.empty_cache()

    summary = {}
    for microbatch, trials in results.items():
        spans = [elapsed for trial in trials for elapsed in trial.get("seconds_per_update", [])]
        summary[microbatch] = {
            "accumulation": EFFECTIVE_BATCH // microbatch,
            "successful_trials": sum(trial["status"] == "ok" for trial in trials),
            "measured_updates": len(spans),
            "median_seconds_per_update": statistics.median(spans) if spans else None,
            "samples_per_second": EFFECTIVE_BATCH / statistics.median(spans) if spans else None,
            "peak_allocated_gib": max(trial["peak_allocated_gib"] for trial in trials),
            "peak_reserved_gib": max(trial["peak_reserved_gib"] for trial in trials),
            "trials": trials,
        }
    write_json(args.out, {"configuration": metadata, "results": summary})


if __name__ == "__main__":
    main()
