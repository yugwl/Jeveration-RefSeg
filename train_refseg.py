import argparse
import json
import math
import os
import random
import re
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from eval_mask_codec import PROMPT, THRESHOLD, score
from jeveration import config
from jeveration.backbone import load_backbone, load_text_tokenizer
from jeveration.model import Jeveration
from jeveration.prompts import SourcePromptTokenizer, build_prefix, vision_tokens
from jeveration.tokenizer import ImageCodec
from modeling.tatitok import TATiTok
from refseg_finetune_data import ReferringDataset, load_refcoco_eval, load_stamp_eval, paired_rows, read_jsonl


EXPECTED_TRAINABLE = 374_419_456
LORA_NAME = re.compile(r"lm\.layers\.(\d+)\..+\.lora_[AB]$")
HEAD_PREFIXES = ("head.blocks.6.", "head.blocks.7.", "code_head.", "code_wide.")
INSTRUCTION = "Generate a binary segmentation mask for the following target: "


class ReferringModel(nn.Module):
    def __init__(self, weights, device):
        super().__init__()
        backbone = str(weights / "qwen")
        self.generator = Jeveration(*load_backbone(backbone, torch.bfloat16)).to(device)
        self.generator.load_weights(weights / "jeveration" / "jeveration.pt")
        self.prompt_tokenizer = SourcePromptTokenizer(load_text_tokenizer(backbone))

    def forward(self, images, expressions):
        model = self.generator
        features, grid = vision_tokens(model.visual, images)
        tokens = [self.prompt_tokenizer.encode(INSTRUCTION + expression.strip())
                  for expression in expressions]
        prefix = build_prefix(model.lm, self.prompt_tokenizer, features, grid, tokens)
        state = model.mask_emb.reshape(1, 1, -1).expand(len(images), config.NUM_CODES, -1)
        mask_fraction = torch.ones(len(images), device=state.device, dtype=torch.float32)
        return model.code_logits(None, None, state, mask_fraction, prefix=prefix)


def configure_trainable(generator):
    lora, head = {}, {}
    for name, param in generator.named_parameters():
        match = LORA_NAME.fullmatch(name)
        if match and int(match[1]) >= 16:
            lora[name] = param.requires_grad_(True)
        elif name.startswith(HEAD_PREFIXES):
            head[name] = param.requires_grad_(True)
    trainable = {**lora, **head}
    if sum(p.numel() for p in trainable.values()) != EXPECTED_TRAINABLE:
        raise ValueError("Trainable parameter count does not match the 374M configuration")
    if {key for key, value in generator.named_parameters() if value.requires_grad} != set(trainable):
        raise ValueError("Unexpected trainable parameter outside the agreed configuration")
    return lora, head


def load_mask_encoder(weights, device):
    folder = weights / "tatitok"
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        encoder = TATiTok(cfg)
    del encoder.decoder
    state = {key: value for key, value in load_file(folder / "model.safetensors").items()
             if not key.startswith("decoder.")}
    encoder.load_state_dict(state, strict=True, assign=True)
    return encoder.to(device).eval().requires_grad_(False), cfg["dataset"]["preprocessing"]["crop_size"]


@torch.no_grad()
def encode_mask(encoder, masks, device):
    rgb = masks[:, None].to(device=device, dtype=torch.float32, non_blocking=True).expand(-1, 3, -1, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, result = encoder.encode(rgb)
    return result["min_encoding_indices"][:, 0].long()


def make_loader(rows, image_size, mask_size, batch, workers, sampler=None, panorama=False, token_mask_size=None):
    dataset = ReferringDataset(rows, image_size, mask_size, panorama=panorama, token_mask_size=token_mask_size)
    return DataLoader(dataset, batch_size=batch, num_workers=workers, sampler=sampler, pin_memory=True)


class Evaluator:
    def __init__(self, weights, device, rows, pairs, image_size, batch, workers, panorama,
                 mask_encoder=None, token_mask_size=None):
        self.device = device
        self.codec = ImageCodec(tatitok=str(weights / "tatitok"), clip=str(weights / "clip")).to(device)
        self.codec.load_decoder(weights / "jeveration" / "decoder512.pt")
        self.guidance = self.codec.text_guidance([PROMPT]).float()
        self.rows = rows
        self.pairs = pairs
        self.loader = make_loader(rows + pairs, image_size, 512, batch, workers, panorama=panorama,
                                  token_mask_size=token_mask_size)
        self.mask_encoder = mask_encoder

    @torch.inference_mode()
    def evaluate(self, model, loss_only=False):
        if loss_only and self.mask_encoder is None:
            raise ValueError("Loss-only evaluation requires a mask encoder")
        model.eval()
        counts = []
        pair_masks = []
        loss_sums = []
        for batch in self.loader:
            images, expressions, targets = batch[:3]
            previous = len(loss_sums) if loss_only else len(counts)
            scored_count = min(len(images), max(0, len(self.rows) - previous))
            if loss_only and scored_count == 0:
                break
            logits = model(images.to(self.device, non_blocking=True), expressions)
            if self.mask_encoder is not None and scored_count:
                target_ids = encode_mask(self.mask_encoder, batch[3][:scored_count], self.device)
                losses = F.cross_entropy(logits[:scored_count].float().transpose(1, 2), target_ids,
                                         reduction="none")
                loss_sums.extend(losses.sum(dim=1).cpu().tolist())
            if loss_only:
                continue
            codes = logits.argmax(dim=-1)
            vectors = self.codec.codebook[codes].permute(0, 2, 1).unsqueeze(2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rgb = self.codec.decoder(vectors, self.guidance.expand(len(images), -1, -1))
            preds = rgb.float().clamp_(0, 1).mean(dim=1) >= THRESHOLD
            targets = targets.to(self.device, non_blocking=True)
            intersection = (preds & targets).sum(dim=(1, 2))
            union = (preds | targets).sum(dim=(1, 2))
            empty = ~preds.any(dim=(1, 2))
            counts.extend(torch.stack((intersection, union, empty), dim=1).cpu().tolist())
            pair_start = max(0, len(self.rows) - previous)
            pair_masks.extend(zip(preds[pair_start:].cpu(), targets[pair_start:].cpu(), strict=True))
        model.train()
        if loss_only:
            return self.loss_metrics(loss_sums)
        scored = counts[:len(self.rows)]
        positive, negative = [], []
        for row, pixels in zip(self.rows, scored, strict=True):
            (negative if row.get("empty_target", False) else positive).append(pixels)
        metrics = score(positive, np.ones(len(positive), dtype=np.int64))
        metrics["total_expressions"] = len(scored)
        metrics["empty_targets"] = len(negative)
        by_split = {}
        for row, pixels in zip(self.rows, scored, strict=True):
            if "split" in row:
                by_split.setdefault(row["split"], []).append(pixels)
        if by_split:
            metrics["by_split"] = {key: score(items, np.ones(len(items), dtype=np.int64))
                                   for key, items in by_split.items()}
        if self.mask_encoder is not None:
            losses = self.loss_metrics(loss_sums)
            for name, values in losses.pop("by_split").items():
                metrics["by_split"][name].update(values)
            metrics.update(losses)
        if negative:
            metrics["correct_empty_predictions"] = sum(row[2] for row in negative)
        if self.pairs:
            paired = zip(pair_masks[::2], pair_masks[1::2], strict=True)
            wins = []
            details = []
            for index, ((pa, a), (pb, b)) in enumerate(paired):
                aa, ab, ba, bb = (float((p & t).sum() / (p | t).sum().clamp_min(1))
                                  for p, t in ((pa, a), (pa, b), (pb, a), (pb, b)))
                wins.append(aa > ab and bb > ba)
                details.append({
                    "image_key": self.pairs[index * 2]["image_key"],
                    "expression_a": self.pairs[index * 2]["expression"],
                    "expression_b": self.pairs[index * 2 + 1]["expression"],
                    "iou_aa": aa, "iou_ab": ab, "iou_ba": ba, "iou_bb": bb,
                })
            metrics["distinct_target_pairs"] = len(wins)
            metrics["both_targets_correct"] = int(sum(wins))
            metrics["pair_details"] = details
        return metrics

    def loss_metrics(self, loss_sums):
        loss_by_split = {}
        for row, value in zip(self.rows, loss_sums, strict=True):
            if "split" in row:
                loss_by_split.setdefault(row["split"], []).append(value)
        tokens = len(loss_sums) * config.NUM_CODES
        by_split = {}
        for name, values in loss_by_split.items():
            split_tokens = len(values) * config.NUM_CODES
            by_split[name] = {"val_loss": math.fsum(values) / split_tokens, "val_tokens": split_tokens}
        return {"val_loss": math.fsum(loss_sums) / tokens, "val_tokens": tokens, "by_split": by_split}


def atomic_save(value, path):
    pending = path.with_suffix(".tmp")
    torch.save(value, pending)
    pending.replace(path)


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def data_order(length, seed, epoch, rank, world, start, stop):
    rng = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(length, generator=rng)
    return order[start + rank:stop:world].tolist()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--ref-index", type=Path)
    parser.add_argument("--ref-annotations", type=Path)
    parser.add_argument("--ref-images", type=Path)
    parser.add_argument("--ref-eval-manifest", type=Path)
    parser.add_argument("--panorama-eval", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--eval-size", type=int, default=512)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--first-save-step", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--lora-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-fraction", type=float, default=0.90)
    parser.add_argument("--overfit", type=int, default=0)
    parser.add_argument("--eval-before", action="store_true")
    parser.add_argument("--val-loss", action="store_true")
    parser.add_argument("--val-loss-every", type=int, default=0)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--continue-from", type=Path,
                        help="Start a new run from the full last.pt checkpoint of a completed run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.overfit < 0 or args.overfit % 2 or args.image_size % 32 or args.eval_size < 1:
        parser.error("Overfit must be an even sample count, image size a multiple of 32, and eval size positive")
    if min(args.microbatch, args.accum, args.eval_every, args.eval_batch, args.log_every, args.epochs) < 1:
        parser.error("Batch sizes, epoch count, logging and evaluation intervals must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if min(args.save_every, args.first_save_step) < 0:
        parser.error("Checkpoint intervals must be nonnegative")
    if args.val_loss_every < 0 or (args.val_loss_every and not args.val_loss):
        parser.error("--val-loss-every must be nonnegative and requires --val-loss")
    if args.warmup_steps is not None and args.warmup_steps < 1:
        parser.error("--warmup-steps must be positive")
    if args.panorama_eval is None and args.ref_eval_manifest is None and None in (args.ref_index, args.ref_annotations, args.ref_images):
        parser.error("Provide --panorama-eval or all three RefCOCO paths")
    return args


def main():
    args = parse_args()
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=20), device_id=device)

    rows = read_jsonl(args.train_manifest)
    panorama = args.panorama_eval is not None
    if panorama:
        evaluation_rows = read_jsonl(args.panorama_eval)
        excluded_images = {row["image_key"] for row in evaluation_rows}
    elif args.ref_eval_manifest is not None:
        evaluation_rows, excluded_images = load_stamp_eval(args.ref_eval_manifest)
    else:
        ref_splits, excluded_images = load_refcoco_eval(args.ref_index, args.ref_annotations, args.ref_images)
        evaluation_rows = ref_splits["val"]
    if {row["image_key"] for row in rows} & excluded_images:
        raise ValueError("Training manifest contains evaluation images")
    if args.overfit:
        rows = paired_rows(rows, args.overfit // 2, args.seed)
    batch = world * args.microbatch * args.accum
    updates_per_epoch = len(rows) // batch
    if not updates_per_epoch:
        raise ValueError("Effective batch exceeds the training sample count")
    steps = args.steps or args.epochs * updates_per_epoch
    schedule_steps = steps
    source_config = None
    if args.continue_from is not None:
        source_config = json.loads((args.continue_from.parent / "config.json").read_text(encoding="utf-8"))
        schedule_steps = source_config.get("schedule_steps", source_config["total_steps"])
        if source_config["total_steps"] >= steps:
            raise ValueError("The requested total updates must extend beyond the source run")
    resume_at = 0
    best_miou = -1.0
    run_config = {**vars(args), "effective_batch": batch, "world_size": world, "total_steps": steps,
                  "train_rows": len(rows), "updates_per_epoch": updates_per_epoch,
                  "trainable_parameters": EXPECTED_TRAINABLE, "schedule_steps": schedule_steps}
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in run_config.items()}
    run_config.pop("resume")
    if not args.val_loss_every:
        run_config.pop("val_loss_every")
    if args.warmup_steps is None:
        run_config.pop("warmup_steps")
    if source_config is not None:
        preserved = ("train_manifest", "weights", "image_size", "seed", "effective_batch", "world_size",
                     "train_rows", "updates_per_epoch", "trainable_parameters", "lora_lr", "head_lr")
        if any(source_config[key] != run_config[key] for key in preserved):
            raise ValueError("The continuation changed the original training configuration")
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=args.resume)
        if args.resume:
            prior = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
            prior.setdefault("continue_from", None)
            prior.setdefault("val_loss", False)
            prior.setdefault("schedule_steps", prior["total_steps"])
            if prior != run_config:
                raise ValueError("Resume must use the original run configuration")
        else:
            write_json(args.out / "config.json", run_config)
        print(json.dumps(run_config), flush=True)
    if world > 1:
        dist.barrier()

    model = ReferringModel(args.weights, device)
    lora, head = configure_trainable(model.generator)
    trainable = {**lora, **head}
    optimizer = torch.optim.AdamW([{"params": list(lora.values()), "lr": args.lora_lr},
                                   {"params": list(head.values()), "lr": args.head_lr}],
                                  weight_decay=0.01, fused=True)
    warmup = args.warmup_steps or max(1, min(100, schedule_steps // 20))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, schedule_steps - warmup))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    checkpoint = args.out / "last.pt" if args.resume else args.continue_from
    if checkpoint is not None:
        saved = torch.load(checkpoint, mmap=True, weights_only=True, map_location="cpu")
        if saved["trainable"].keys() != trainable.keys():
            raise ValueError("Checkpoint trainable parameter names differ")
        resume_at = saved["step"]
        if not args.resume and resume_at != source_config["total_steps"]:
            raise ValueError("The continuation source must be the final full-state checkpoint")
        if saved["scheduler"]["last_epoch"] != resume_at:
            raise ValueError("The checkpoint scheduler position differs from its optimizer step")
        with torch.no_grad():
            for name, value in trainable.items():
                value.copy_(saved["trainable"][name])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if args.resume:
            best_miou = saved["best_miou"]
        if rank == 0:
            print(f"Restored optimizer and scheduler from {checkpoint} at step {resume_at}, "
                  f"learning rates {scheduler.get_last_lr()}", flush=True)
        del saved
    mask_encoder, mask_size = load_mask_encoder(args.weights, device)
    wrapped = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                                      gradient_as_bucket_view=True) if world > 1 else model
    evaluator = None
    if rank == 0:
        pool = evaluation_rows
        if args.overfit:
            eval_rows = rows
        elif args.ref_eval_manifest is not None and not panorama:
            rng = random.Random(args.seed)
            eval_rows = [row for split_rows in pool.values()
                         for row in rng.sample(split_rows, min(args.eval_size, len(split_rows)))]
            pool = [row for split_rows in pool.values() for row in split_rows]
        else:
            eval_rows = random.Random(args.seed).sample(pool, min(args.eval_size, len(pool)))
        if args.overfit and args.ref_eval_manifest is not None and not panorama:
            pool = rows
        eval_pairs = rows if args.overfit else paired_rows(pool, 48, args.seed)
        evaluator = Evaluator(args.weights, device, eval_rows, eval_pairs, args.image_size,
                              args.eval_batch, args.workers, panorama,
                              mask_encoder=mask_encoder if args.val_loss else None,
                              token_mask_size=mask_size if args.val_loss else None)

    step = resume_at
    started = time.monotonic()

    def save_checkpoint(metrics=None):
        nonlocal best_miou
        state = {"step": step, "image_size": args.image_size,
                 "trainable": {name: value.detach().cpu() for name, value in trainable.items()}}
        if metrics is not None and metrics["mIoU"] > best_miou:
            best_miou = metrics["mIoU"]
            atomic_save(state, args.out / "best.pt")
            write_json(args.out / "best_metrics.json", metrics)
        atomic_save({**state, "best_miou": best_miou, "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict()}, args.out / "last.pt")

    def evaluate(save=True):
        if evaluator is not None:
            metrics = evaluator.evaluate(model)
            metrics["step"] = step
            metrics["split"] = "overfit_train" if args.overfit else (
                "panorama_holdout" if panorama else
                "refcoco_family_val" if args.ref_eval_manifest is not None else "refcoco_unc_val"
            )
            write_json(args.out / f"eval-{step:06d}.json", metrics)
            public_metrics = {key: val for key, val in metrics.items() if key != "pair_details"}
            print(f"Evaluation {json.dumps(public_metrics)}", flush=True)
            if save and step > 0:
                save_checkpoint(metrics)
        if world > 1:
            dist.barrier()

    def evaluate_loss():
        if evaluator is not None:
            metrics = evaluator.evaluate(model, loss_only=True)
            metrics.update(step=step, examples_seen=step * batch)
            write_json(args.out / f"val-loss-{step:06d}.json", metrics)
            print(f"Validation loss {json.dumps(metrics)}", flush=True)
        if world > 1:
            dist.barrier()

    model.train()
    if args.eval_before and not args.resume:
        if args.val_loss_every:
            evaluate_loss()
        else:
            evaluate(save=False)
    totals = torch.zeros(2, device=device)
    limit = updates_per_epoch * batch
    while step < steps:
        epoch = step // updates_per_epoch
        start = (step % updates_per_epoch) * batch
        sampler = data_order(len(rows), args.seed, epoch, rank, world, start, limit)
        loader = make_loader(rows, args.image_size, mask_size, args.microbatch, args.workers, sampler, panorama)
        optimizer.zero_grad(set_to_none=True)
        for i, (images, expressions, target) in enumerate(loader, start=1):
            sync = i % args.accum == 0
            with wrapped.no_sync() if world > 1 and not sync else nullcontext():
                target_ids = encode_mask(mask_encoder, target, device)
                logits = wrapped(images.to(device, non_blocking=True), expressions)
                loss = F.cross_entropy(logits.float().transpose(1, 2), target_ids)
                (loss / args.accum).backward()
            totals[0] += loss.detach() / args.accum
            totals[1] += (logits.detach().argmax(dim=-1) == target_ids).float().mean() / args.accum
            if not sync:
                continue
            if step == resume_at:
                for label, group in (("LoRA", lora), ("image head", head)):
                    bad = [name for name, weight in group.items() if weight.grad is None]
                    norms = [weight.grad.detach().abs().max() for weight in group.values() if weight.grad is not None]
                    if bad or not bool(torch.stack(norms).max() > 0):
                        raise ValueError(f"Invalid gradients for {label}: {bad[:4]}")
            grad_norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == resume_at + 1 or step % args.log_every == 0 or step == steps:
                if world > 1:
                    dist.all_reduce(totals, op=dist.ReduceOp.AVG)
                record = {"step": step, "examples_seen": step * batch,
                          "loss": float(totals[0]), "token_accuracy": float(totals[1]),
                          "grad_norm": float(grad_norm), "elapsed_s": time.monotonic() - started,
                          "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30}
                if rank == 0:
                    print(f"Optimizer {json.dumps(record)}", flush=True)
                    with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
            totals.zero_()
            if step % args.eval_every == 0 or step == steps:
                evaluate()
            else:
                if step == args.first_save_step or (args.save_every and step % args.save_every == 0):
                    if rank == 0:
                        save_checkpoint()
                        print(f"Saved checkpoint at step {step}", flush=True)
                    if world > 1:
                        dist.barrier()
                if args.val_loss_every and step % args.val_loss_every == 0:
                    evaluate_loss()
            if step == steps:
                break
    if rank == 0:
        write_json(args.out / "complete.json", {"step": step, "examples_seen": step * batch,
                                               "best_mIoU": best_miou})
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
