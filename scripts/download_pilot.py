"""Fetch pinned public numeric records. HTTPS_PROXY is honored by Requests."""
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = "Voxel51/rh20t-cfg1-28ep"
REVISION = "19bce6cce0ceb93887e2b5bf93910a5d041597e1"


def main():
    hashes = json.loads((ROOT / "data/manifests/pilot_sha256.json").read_text())
    for name, expected in hashes.items():
        target = ROOT / "data/raw/rh20t_pilot" / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(name)


if __name__ == "__main__":
    main()
