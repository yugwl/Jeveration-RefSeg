import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval_stamp_refseg import load_model
from eval_mask_codec import PROMPT, THRESHOLD
from jeveration.tokenizer import ImageCodec


def main():
    parser = argparse.ArgumentParser(description="Predict a binary mask for an image and an expression.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("--text must contain a referring expression")
    if args.output.suffix.lower() != ".png" or args.image.resolve() == args.output.resolve():
        parser.error("Choose a PNG output path distinct from the input image")
    device = torch.device("cuda", 0)
    checkpoint = args.checkpoint or args.weights / "refseg" / "best.pt"
    model, image_size, step = load_model(args.weights, checkpoint, device)
    with Image.open(args.image) as image:
        rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(rgb)).unsqueeze(0).to(device)
    codec = ImageCodec(tatitok=str(args.weights / "tatitok"), clip=str(args.weights / "clip")).to(device)
    codec.load_decoder(args.weights / "jeveration" / "decoder512.pt")
    with torch.inference_mode():
        codes = model(pixels, [args.text]).argmax(dim=-1)
        decoded = codec.decode(codes, [PROMPT])
        foreground = decoded.clamp(0, 1).mean(dim=1)[0] >= THRESHOLD
    mask = foreground.cpu().numpy().astype(np.uint8) * 255
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output)
    print(f"Step {step} | {args.output} | foreground {np.count_nonzero(mask) / mask.size:.2%}")


if __name__ == "__main__":
    main()
