import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from huggingface_hub import hf_hub_download


CHECKPOINT_URL = "https://modelscope.cn/models/PeiDeyu/Jeveration-RefSeg/resolve/master/best.pt"
CHECKPOINT_SHA256 = "82d4a3c159c0c3e8c822c0f7cdf21dccd8f7b9b9c156bf4c62805414679ae405"


def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect file size: {path}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
    print(f"Verified {path}")


def download_checkpoint(path):
    size = 1497734093
    if path.exists():
        verify(path, size, CHECKPOINT_SHA256)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with requests.get(CHECKPOINT_URL, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(4 * 1024 * 1024):
                    output.write(chunk)
        verify(temporary, size, CHECKPOINT_SHA256)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--include-source-decoder", action="store_true",
                        help="Also fetch the source decoder used by smoke_jeveration.py")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("weights_manifest_full.txt")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        directory, repo, revision, filename, size, digest = line.split()
        if filename == "source_decoder512.pt" and not args.include_source_decoder:
            continue
        target = args.weights / directory / filename
        if not target.exists():
            hf_hub_download(repo, filename, revision=revision, local_dir=target.parent)
        verify(target, int(size), digest)
    download_checkpoint(args.weights / "refseg" / "best.pt")


if __name__ == "__main__":
    main()
