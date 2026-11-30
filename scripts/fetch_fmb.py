"""Download only FMB metadata and numeric Parquet files, without media."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
dest = ROOT / "data/raw/fmb"
dest.mkdir(parents=True, exist_ok=True)
repo = "robot-lev/fmb"
def fetch(url):
    if os.environ.get("FMB_WINDOWS_PROXY"):
        return subprocess.check_output(["/mnt/c/Windows/System32/curl.exe","-fsSL","--retry","2","--max-time","180","-x",os.environ["FMB_WINDOWS_PROXY"],url])
    with urlopen(url,timeout=180) as response:
        return response.read()
if __name__ == "__main__":
    manifest = ROOT / "data/manifests/fmb.json"
    revision = json.loads(manifest.read_text())["revision"] if manifest.exists() else "main"
    meta=json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}"))
    revision=meta["sha"]
    files=[x["rfilename"] for x in meta["siblings"] if x["rfilename"].startswith("data/") and x["rfilename"].endswith(".parquet")]
    print("files",len(files),files[:4],flush=True)
    checks={}
    for name in ["meta/info.json","README.md","meta/fmb_episodes.json","meta/tasks.parquet",*files[:2]]:
        target=dest/Path(name).name
        data=target.read_bytes() if target.exists() and manifest.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==json.loads(manifest.read_text())["sha256"].get(name) else fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}")
        (dest/Path(name).name).write_bytes(data)
        checks[name]=hashlib.sha256(data).hexdigest()
        print(name,len(data),flush=True)
    manifest.write_text(json.dumps(dict(repo=repo,revision=revision,sha256=checks),indent=2))
