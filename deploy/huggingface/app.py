"""Hugging Face Space entry point (Gradio SDK).

Fetches the code and the Git LFS index files from the GitHub repo on startup, so
GitHub stays the single source of truth. Restart the Space to pick up new commits.
"""

import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = os.getenv("GITHUB_REPO", "borok123123/multimodal-image-retrieval")
REF = os.getenv("GITHUB_REF", "main")
ROOT = Path(__file__).resolve().parent / "repo"
INDEX_FILES = ["clip_embed.image_index.faiss", "clip_embed.text_index.faiss"]


def fetch_repo() -> None:
    data = ROOT / "data"
    if (ROOT / "retrieval.py").exists() and all((data / f).exists() and (data / f).stat().st_size > 1_000_000 for f in INDEX_FILES):
        return
    print(f"Downloading {REPO}@{REF} ...", flush=True)
    raw = urllib.request.urlopen(f"https://codeload.github.com/{REPO}/tar.gz/{REF}").read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts[1:]  # drop "<repo>-<ref>/"
            if not parts or ".." in parts or not (member.isfile() or member.isdir()):
                continue
            target = ROOT.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    for name in INDEX_FILES:  # the tarball only holds LFS pointers for these
        print(f"Downloading {name} ...", flush=True)
        urllib.request.urlretrieve(f"https://media.githubusercontent.com/media/{REPO}/{REF}/data/{name}", ROOT / "data" / name)


fetch_repo()
sys.path.insert(0, str(ROOT))

from gradio_app import build_demo, get_engine  # noqa: E402

get_engine()  # load CLIP + indexes before the first visitor arrives
build_demo().launch()
