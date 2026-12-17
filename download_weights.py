import argparse
import hashlib
import time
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


def fetch_part(session, start, end, size):
    headers = {"Range": f"bytes={start}-{end}"}
    expected = f"bytes {start}-{end}/{size}"
    for attempt in range(4):
        try:
            with session.get(CHECKPOINT_URL, headers=headers, timeout=(15, 45), stream=True) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != expected:
                    raise IOError("Unexpected checkpoint range")
                data = response.content
                if len(data) != end - start + 1:
                    raise IOError("Incomplete checkpoint range")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download_checkpoint(path):
    size = 1497734093
    if path.exists():
        verify(path, size, CHECKPOINT_SHA256)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        part_size = 64 * 1024 * 1024
        with requests.Session() as session, temporary.open("wb") as output:
            for start in range(0, size, part_size):
                end = min(size, start + part_size) - 1
                output.write(fetch_part(session, start, end, size))
                print(f"Downloaded {end + 1:,} / {size:,} bytes")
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
