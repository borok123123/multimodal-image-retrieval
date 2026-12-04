# CLIP Cross-Modal Image Retrieval

Semantic search across the Flickr8k dataset in both directions:

- **Text → Image**: type a description ("a white dog running on the beach") and get the closest photos.
- **Image → Text**: upload a photo and get the closest human-written captions.

Built with OpenAI's CLIP (ViT-B/32) for 512-D embeddings, FAISS for nearest-neighbour search, Streamlit for the UI and FastAPI for a REST API.

## How it works

```
offline (notebooks/clip-cross-modal-indexing.ipynb)
  8,091 images   --CLIP image encoder--> L2-normalise --> FAISS IndexFlatIP (data/clip_embed.image_index.faiss)
  40,201 captions --CLIP text encoder--> L2-normalise --> FAISS IndexFlatIP (data/clip_embed.text_index.faiss)

online (retrieval.py, used by app.py and main.py)
  query text  -> CLIP text encoder  -> normalise -> search image index -> filenames + captions
  query image -> CLIP image encoder -> normalise -> search text index  -> captions
```

Because every vector is unit-length, FAISS's inner product equals cosine similarity.

## Results (500 random captions / images, from the notebook)

| Direction | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| Text → Image Recall | 0.304 | 0.506 | 0.632 | 0.728 |
| Image → Text Precision | 0.438 | 0.306 | 0.205 | 0.126 |

Zero-shot: CLIP is used as-is, with no fine-tuning on Flickr8k.

## Run locally

```bash
pip install -r requirements.txt

streamlit run app.py            # UI at http://localhost:8501
python gradio_app.py            # or the Gradio UI at http://localhost:7860 (pip install gradio)
uvicorn main:app --port 8000    # API docs at http://localhost:8000/docs
```

The FAISS indexes are stored with Git LFS, so run `git lfs install` before cloning.

### Where the photos come from

The Flickr8k pictures (~1 GB) are not in this repo. The app looks for each file in:

1. `data/images/` (or the folder in the `IMAGE_DIR` environment variable). Put the Kaggle
   [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k) `Images/` files here for fully offline use.
2. Otherwise it downloads the single file on demand from a public Hugging Face copy of Flickr8k
   (`IMAGE_REPO`, default `Arabic-Clip/Arabic_Flicker_8k`, folder `photos/`) and caches it.

If neither has the file, the result is still listed with its filename and captions.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Index sizes |
| GET | `/search?q=<text>&k=4` | Text → image (k from 1 to 50) |
| POST | `/search/image?k=5` | Image → caption (multipart field `file`) |

```bash
curl "http://localhost:8000/search?q=children%20playing%20in%20snow&k=3"
curl -F "file=@dog.jpg" "http://localhost:8000/search/image?k=5"
```

## Live demo

**[huggingface.co/spaces/kamalboro123/clip-image-retrieval](https://huggingface.co/spaces/kamalboro123/clip-image-retrieval)**
(free ZeroGPU Space; the first load after it has been asleep takes a minute or two)

## Deploy

`deploy/huggingface/` holds the Space files. `app.py` there downloads this repo (code plus the
Git LFS indexes) on startup and launches the Gradio front end (`gradio_app.py`), so GitHub stays the single
source of truth: push here, then restart the Space. A `Dockerfile` that runs the Streamlit app is also
included, for Docker hosts (Docker Spaces need billing on Hugging Face).

## Project structure

```
app.py              Streamlit UI (two tabs)
gradio_app.py       Gradio UI (same features, used by the Hugging Face Space)
main.py             FastAPI service
retrieval.py        Shared engine: model loading, embedding, FAISS search, image lookup
data/               FAISS indexes (Git LFS) + Flickr8k captions CSV
notebooks/          Indexing and evaluation notebook (Kaggle, GPU)
deploy/huggingface/ Space Dockerfile + card
```
