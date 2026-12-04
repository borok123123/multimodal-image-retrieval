"""Gradio front end for the retrieval engine (used for the Hugging Face Space).

Run locally:  python gradio_app.py

On a ZeroGPU Space the `spaces` package must be imported before torch, and GPU work
must happen inside @spaces.GPU functions. Elsewhere `spaces` is absent and the
decorator is a no-op, so the same file runs locally on CPU.
"""

try:
    import spaces  # noqa: F401  (must precede any torch import)
except ImportError:
    spaces = None

import gradio as gr
from PIL import Image, ImageDraw

from retrieval import RetrievalEngine, load_flickr_image

_engine: RetrievalEngine | None = None


def _gpu(fn):
    return spaces.GPU(duration=30)(fn) if spaces is not None else fn


def get_engine() -> RetrievalEngine:
    global _engine
    if _engine is None:
        _engine = RetrievalEngine()
    return _engine


@_gpu
def _search_images(query: str, k: int):
    return get_engine().search_images(query, k)


@_gpu
def _search_captions(image: Image.Image, k: int):
    return get_engine().search_captions(image, k)


def _placeholder(filename: str) -> Image.Image:
    img = Image.new("RGB", (300, 300), (225, 225, 225))
    ImageDraw.Draw(img).text((10, 140), f"image unavailable\n{filename}", fill=(60, 60, 60))
    return img


def text_to_image(query: str, k: int):
    if not query or not query.strip():
        return [], "Type a description to search."
    hits = _search_images(query, int(k))
    gallery, lines = [], []
    for h in hits:
        picture = load_flickr_image(h.filename) or _placeholder(h.filename)
        gallery.append((picture, f"#{h.rank} · {h.score:.3f}"))
        first = h.captions[0] if h.captions else ""
        lines.append(f"**#{h.rank}** `{h.filename}` (similarity {h.score:.3f}): {first}")
    return gallery, "\n\n".join(lines)


def image_to_text(image: Image.Image, k: int):
    if image is None:
        return "Upload an image to search."
    hits = _search_captions(image, int(k))
    return "\n\n".join(
        f"**#{h.rank}** ({h.score:.3f}) {h.caption}  \n<sub>from {', '.join(h.filenames[:3])}</sub>" for h in hits
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="CLIP Cross-Modal Image Retrieval") as demo:
        gr.Markdown(
            "# 🔍 CLIP Cross-Modal Image Retrieval\n"
            "Search 8,091 Flickr8k photos with plain English, or upload a photo to find matching captions. "
            "CLIP ViT-B/32 embeddings + FAISS cosine search.  \n"
            "By **Kamal Boro** · [GitHub](https://github.com/borok123123/multimodal-image-retrieval)"
        )
        with gr.Tab("Text → Image"):
            with gr.Row():
                query = gr.Textbox(label="Describe the scene", placeholder="a white dog running on the beach", scale=4)
                k_img = gr.Slider(1, 12, value=4, step=1, label="Results", scale=1)
            go = gr.Button("Search", variant="primary")
            gallery = gr.Gallery(label="Matches", columns=4, height="auto")
            details = gr.Markdown()
            gr.Examples(
                ["a white dog running on the beach", "children playing in the snow", "a man riding a bike on a dirt road"],
                inputs=query,
            )
            go.click(text_to_image, [query, k_img], [gallery, details])
            query.submit(text_to_image, [query, k_img], [gallery, details])
        with gr.Tab("Image → Text"):
            with gr.Row():
                upload = gr.Image(type="pil", label="Upload a photo")
                with gr.Column():
                    k_cap = gr.Slider(1, 12, value=5, step=1, label="Captions")
                    go2 = gr.Button("Find captions", variant="primary")
                    captions = gr.Markdown()
            go2.click(image_to_text, [upload, k_cap], captions)
            upload.upload(image_to_text, [upload, k_cap], captions)
    return demo


if __name__ == "__main__":
    build_demo().launch()
