"""Core retrieval engine shared by the Streamlit app (app.py) and the FastAPI service (main.py).

Both FAISS indexes were built offline in notebooks/clip-cross-modal-indexing.ipynb:
  * image index  -> one L2-normalised CLIP image embedding per unique Flickr8k image,
                    in the order of metadata["image"].unique()
  * text index   -> one L2-normalised CLIP text embedding per unique caption,
                    in the order of metadata["caption"].unique()
Both are IndexFlatIP, so the inner product returned by FAISS is the cosine similarity.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODEL_NAME = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")

# Where to find the Flickr8k pictures themselves (they are too large for the repo).
#   1. a local folder of the original .jpg files (e.g. the Kaggle "Images" folder), or
#   2. a Hugging Face dataset repo that holds the same files one by one.
IMAGE_DIR = Path(os.getenv("IMAGE_DIR", DATA_DIR / "images"))
IMAGE_REPO = os.getenv("IMAGE_REPO", "Arabic-Clip/Arabic_Flicker_8k")
IMAGE_REPO_SUBDIR = os.getenv("IMAGE_REPO_SUBDIR", "photos")

MAX_K = 50


def _as_tensor(features) -> torch.Tensor:
    """Return the projected embedding tensor from get_*_features().

    transformers < 5 returns a tensor; transformers >= 5 returns a
    BaseModelOutputWithPooling whose pooler_output holds the projected embedding.
    """
    if isinstance(features, torch.Tensor):
        return features
    pooled = getattr(features, "pooler_output", None)
    if pooled is not None:
        return pooled
    raise TypeError(f"Unexpected CLIP feature output type: {type(features).__name__}")


def _normalise(vecs: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vecs, dtype="float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(vecs / norms, dtype="float32")


@dataclass
class ImageHit:
    rank: int
    filename: str
    score: float
    captions: list[str]


@dataclass
class CaptionHit:
    rank: int
    caption: str
    score: float
    filenames: list[str]


class RetrievalEngine:
    def __init__(self, data_dir: Path = DATA_DIR, model_name: str = MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

        self.image_index = faiss.read_index(str(data_dir / "clip_embed.image_index.faiss"))
        text_index_path = data_dir / "clip_embed.text_index.faiss"
        self.text_index = faiss.read_index(str(text_index_path)) if text_index_path.exists() else None

        self.metadata = pd.read_csv(data_dir / "flickr8k_metadata.csv")
        self.unique_images = self.metadata["image"].unique()
        self.unique_captions = self.metadata["caption"].unique()
        self._captions_by_image = self.metadata.groupby("image", sort=False)["caption"].apply(list).to_dict()
        self._images_by_caption = self.metadata.groupby("caption", sort=False)["image"].apply(list).to_dict()

        # Guard against the index and metadata drifting apart (e.g. a re-exported CSV).
        if self.image_index.ntotal != len(self.unique_images):
            raise ValueError(
                f"Image index has {self.image_index.ntotal} vectors but metadata lists "
                f"{len(self.unique_images)} unique images; rebuild one to match the other."
            )
        if self.text_index is not None and self.text_index.ntotal != len(self.unique_captions):
            raise ValueError(
                f"Text index has {self.text_index.ntotal} vectors but metadata lists "
                f"{len(self.unique_captions)} unique captions; rebuild one to match the other."
            )

    # ---------- embeddings ----------
    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        feats = _as_tensor(self.model.get_text_features(**inputs))
        return _normalise(feats.cpu().numpy())

    @torch.no_grad()
    def embed_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        feats = _as_tensor(self.model.get_image_features(**inputs))
        return _normalise(feats.cpu().numpy())

    # ---------- search ----------
    @staticmethod
    def _clamp_k(k: int, n: int) -> int:
        return max(1, min(int(k), MAX_K, n))

    def search_images(self, query: str, k: int = 4) -> list[ImageHit]:
        """Text -> image retrieval."""
        query = (query or "").strip()
        if not query:
            raise ValueError("Query text is empty.")
        k = self._clamp_k(k, self.image_index.ntotal)
        scores, ids = self.image_index.search(self.embed_text(query), k)
        hits = []
        for rank, (idx, score) in enumerate(zip(ids[0], scores[0]), start=1):
            if idx < 0:
                continue
            name = str(self.unique_images[idx])
            hits.append(ImageHit(rank, name, float(score), self._captions_by_image.get(name, [])))
        return hits

    def search_captions(self, image: Image.Image, k: int = 5) -> list[CaptionHit]:
        """Image -> caption retrieval (uses the text index)."""
        if self.text_index is None:
            raise RuntimeError("Text index file is missing, so image-to-text search is unavailable.")
        k = self._clamp_k(k, self.text_index.ntotal)
        scores, ids = self.text_index.search(self.embed_image(image), k)
        hits = []
        for rank, (idx, score) in enumerate(zip(ids[0], scores[0]), start=1):
            if idx < 0:
                continue
            cap = str(self.unique_captions[idx])
            hits.append(CaptionHit(rank, cap, float(score), self._images_by_caption.get(cap, [])))
        return hits


# ---------- Flickr8k image files ----------
@lru_cache(maxsize=512)
def load_flickr_image(filename: str) -> Image.Image | None:
    """Return the actual Flickr8k picture for a filename, or None if it can't be found."""
    safe = Path(filename).name  # never allow path traversal
    local = IMAGE_DIR / safe
    if local.is_file():
        return Image.open(local).convert("RGB")
    if not IMAGE_REPO:
        return None
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=IMAGE_REPO,
            repo_type="dataset",
            filename=f"{IMAGE_REPO_SUBDIR}/{safe}" if IMAGE_REPO_SUBDIR else safe,
        )
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def image_from_bytes(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")
