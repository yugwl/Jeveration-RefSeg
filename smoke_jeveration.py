import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from jeveration import JeverationPipeline, config
from jeveration.images import load_square


def save_generation(image, codes, folder, name):
    if image.shape != (1, config.IMAGE_SIZE, config.IMAGE_SIZE, 3) or image.dtype != np.uint8:
        raise ValueError(f"Unexpected output image: {image.shape}, {image.dtype}")
    if image.min() == image.max():
        raise ValueError("Generation returned a single-color image")
    if codes.shape != (1, config.NUM_CODES) or codes.min() < 0 or codes.max() >= config.CODEBOOK_SIZE:
        raise ValueError("Unexpected generated code IDs")
    Image.fromarray(image[0]).save(folder / f"{name}.png")
    return codes[0].tolist()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--memory-fraction", type=float, default=0.40)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    weights = args.weights
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    pipeline = JeverationPipeline(
        weights / "jeveration" / "jeveration.pt",
        decoder=weights / "jeveration" / "decoder512.pt",
        source_decoder=weights / "jeveration" / "source_decoder512.pt",
        backbone=str(weights / "qwen"), tatitok=str(weights / "tatitok"), clip=str(weights / "clip"),
    )
    prompt = "A stone cottage with a thatched roof and a flower garden in the countryside."
    generated, codes = pipeline.text_to_image([prompt], pipeline.generator(0), return_codes=True)
    text_ids = save_generation(generated, codes, args.out, "text_to_image")
    with args.index.open(encoding="utf-8") as handle:
        sample = json.loads(next(handle))
    source = load_square(args.data / "train2014" / sample["geometry"][0])
    Image.fromarray(source).save(args.out / "refcoco_input.png")
    edited, codes = pipeline.image_to_image(source[None], "watercolor",
                                            generator=pipeline.generator(0), return_codes=True)
    image_ids = save_generation(edited, codes, args.out, "refcoco_watercolor")
    summary = {
        "device": torch.cuda.get_device_name(), "seed": 0,
        "text_to_image": {"prompt": prompt, "codes": text_ids},
        "image_to_image": {"task": "watercolor", "image_id": sample["image_id"],
                           "ann_id": sample["ann_id"], "codes": image_ids},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Verified text-to-image and image-to-image on COCO {sample['image_id']}", flush=True)


if __name__ == "__main__":
    main()
