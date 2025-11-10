# app_streamlit.py
import streamlit as st
from PIL import Image
import tempfile
import os
from inference import load_blip, caption_image, vqa_image
from grounding_infer import run_grounding

st.set_page_config(page_title="Satellite VLM Demo", layout="wide")
st.title("Satellite Image → Caption · VQA · Grounding (Demo)")

uploaded = st.file_uploader("Upload satellite image (png/jpg)", type=["png", "jpg", "jpeg"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_column_width=True)

    # Save to temp file for grounding/other scripts
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    img.save(tmp.name)
    img_path = tmp.name

    st.markdown("### Caption")
    if st.button("Generate Caption"):
        with st.spinner("Generating..."):
            processor, model, device = load_blip()
            cap = caption_image(processor, model, device, img_path)
            st.success(cap)

    st.markdown("### Visual Question Answering (VQA)")
    question = st.text_input("Ask a question about the image", value="Is there a river?")
    if st.button("Ask"):
        with st.spinner("Answering..."):
            processor, model, device = load_blip()
            ans = vqa_image(processor, model, device, img_path, question)
            st.write("**Answer:**", ans)

    st.markdown("### Grounding (highlight objects)")
    queries = st.text_input("List queries separated by semicolon", value="building;road;river")
    if st.button("Locate"):
        with st.spinner("Finding..."):
            boxes, labels, scores = run_grounding(img_path, queries.split(";"), threshold=0.2)
            st.image(Image.open(img_path.replace(".png", "_boxes.png")), caption="Detected objects")
            st.write("Found:", list(zip(labels, scores)))

    # cleanup removed files on rerun optionally
    # os.unlink(tmp.name)
