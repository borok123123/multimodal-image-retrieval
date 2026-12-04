# Hugging Face Space (Docker SDK) that builds straight from the GitHub repo.
# To pick up new commits pushed to GitHub: Space -> Settings -> "Factory rebuild".
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git git-lfs \
 && rm -rf /var/lib/apt/lists/* \
 && git lfs install --system

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

ARG REPO=https://github.com/borok123123/multimodal-image-retrieval.git
ARG REF=main
RUN git clone --depth 1 --branch ${REF} ${REPO} . && git lfs pull

# CPU-only PyTorch keeps the image small; then the rest of the requirements.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

# Bake the CLIP weights into the image so cold starts are fast.
RUN python -c "from transformers import CLIPModel, CLIPProcessor; m='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(m); CLIPProcessor.from_pretrained(m)"

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
