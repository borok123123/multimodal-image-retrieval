import streamlit as st

from retrieval import RetrievalEngine, image_from_bytes, load_flickr_image

st.set_page_config(
    page_title="CLIP Cross-Modal Image Retrieval",
    page_icon="🔍",
    layout="wide",
)

# --- SIDEBAR ---
st.sidebar.markdown("### Developer")
st.sidebar.markdown("**Kamal Boro**")
st.sidebar.caption("B.Tech, Chemical Engineering, IIT Madras")
st.sidebar.markdown("[GitHub](https://github.com/borok123123/multimodal-image-retrieval)")
st.sidebar.markdown("---")
st.sidebar.markdown("### How it works")
st.sidebar.info(
    "An offline pipeline embeds all 8,091 Flickr8k images and 40,201 captions with "
    "CLIP ViT-B/32 into 512-D vectors and stores them in two FAISS inner-product "
    "indexes. At query time the text (or uploaded image) is embedded with the same "
    "model and matched against the other modality by cosine similarity. The same "
    "engine is also exposed as a FastAPI REST service (main.py)."
)


@st.cache_resource(show_spinner="Loading CLIP model and FAISS indexes...")
def get_engine() -> RetrievalEngine:
    return RetrievalEngine()


@st.cache_data(show_spinner=False, max_entries=512)
def get_picture(filename: str):
    return load_flickr_image(filename)


try:
    engine = get_engine()
except Exception as e:
    st.error(f"Could not load the model or the index files in data/. Details: {e}")
    st.stop()

st.title("🔍 CLIP Cross-Modal Image Retrieval")
st.markdown("Search 8,091 Flickr8k photos with plain English, or upload a photo to find matching captions.")

tab_text, tab_image = st.tabs(["Text → Image", "Image → Text"])

# --- TEXT -> IMAGE ---
with tab_text:
    query = st.text_input("Describe the scene you're looking for", placeholder="e.g. a white dog running on the beach")
    top_k = st.slider("Number of results", min_value=1, max_value=12, value=4, key="k_img")

    if query.strip():
        with st.spinner("Searching..."):
            try:
                hits = engine.search_images(query, top_k)
            except Exception as e:
                st.error(f"Search failed: {e}")
                hits = []

        if hits:
            st.markdown(f"### Top {len(hits)} matches")
            n_cols = min(len(hits), 4)
            cols = st.columns(n_cols)
            for i, hit in enumerate(hits):
                with cols[i % n_cols]:
                    picture = get_picture(hit.filename)
                    label = f"#{hit.rank} · similarity {hit.score:.3f}"
                    if picture is not None:
                        st.image(picture, caption=label, width="stretch")
                    else:
                        st.warning(f"{label}\n\nImage file unavailable: `{hit.filename}`")
                    with st.expander("Ground-truth captions"):
                        st.caption(f"`{hit.filename}`")
                        for cap in hit.captions:
                            st.markdown(f"- {cap}")

# --- IMAGE -> TEXT ---
with tab_image:
    upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])
    top_k_cap = st.slider("Number of captions", min_value=1, max_value=12, value=5, key="k_cap")

    if upload is not None:
        try:
            picture = image_from_bytes(upload.getvalue())
        except Exception as e:
            st.error(f"Could not read that file as an image: {e}")
            picture = None

        if picture is not None:
            left, right = st.columns([1, 2])
            with left:
                st.image(picture, caption="Your image", width="stretch")
            with right:
                with st.spinner("Searching captions..."):
                    try:
                        cap_hits = engine.search_captions(picture, top_k_cap)
                    except Exception as e:
                        st.error(f"Search failed: {e}")
                        cap_hits = []
                for hit in cap_hits:
                    st.markdown(f"**#{hit.rank}** ({hit.score:.3f}) {hit.caption}")
                    st.caption("from " + ", ".join(f"`{f}`" for f in hit.filenames[:3]))
