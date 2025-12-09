"""
Streamlit UI for face similarity + human detection.
"""

import streamlit as st
import numpy as np
from PIL import Image
import tempfile

from src.inference import classify_image


# ----- CONFIG -----
st.set_page_config(
    page_title="AI Facial Similarity System",
    layout="centered",
    page_icon="🤖"
)

st.title("🤖 AI Facial Similarity & Human Detection System")
st.write("Încarcă o imagine pentru a detecta fața, a calcula embeddng-ul și a evalua similaritatea cu baza CelebA.")


# ----- SIDEBAR SETTINGS -----
st.sidebar.header("Setări Sistem")
emb_path = st.sidebar.text_input("Embeddings:", "results/embeddings.npy")
fnames_path = st.sidebar.text_input("Filenames:", "results/filenames.npy")
clf_path = st.sidebar.text_input("Classifier:", "results/classifier.pkl")
top_k = st.sidebar.slider("Top-K results", 1, 20, 5)


# ----- FILE UPLOAD -----
uploaded_file = st.file_uploader("Încarcă o imagine (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        temp.write(uploaded_file.read())
        temp_path = temp.name

    # Display uploaded image
    st.image(Image.open(temp_path), caption="Imagine încărcată", use_column_width=True)

    st.write("🔍 **Analiză în curs…**")

    # ----- RUN INFERENCE -----
    result = classify_image(
        image_path=temp_path,
        emb_path=emb_path,
        fnames_path=fnames_path,
        classifier_path=clf_path,
        top_k=top_k
    )

    # ----- DISPLAY RESULTS -----
    st.subheader("Rezultat:")

    if not result["face_detected"]:
        st.error("❌ Nu a fost detectată nicio față în imagine.")
    else:
        sim = result["similarity"]
        is_human = result["is_human"]

        # Similarity score
        st.metric(label="Similaritate cu fețele din CelebA", value=f"{sim:.2f}%")

        # Human / Not human
        if is_human:
            st.success("🟩 Fața detectată este **umană** ✔")
        else:
            st.error("🟥 Fața detectată **NU este umană** ❌")

        # Top matches
        st.subheader(f"Top-{top_k} imagini similare:")
        for match in result["top_matches"]:
            st.write(f"- {match['filename']} : {match['score']:.2f}%")

        st.info("Notă: Similaritatea este calculată folosind cosine similarity între embeddingul imaginii încărcate și baza CelebA.")


# ----- FOOTER -----
st.markdown("---")
st.caption("Proiect AI – Recunoaștere facială & autentificare biometrică • CelebA Dataset • Python • Streamlit • FaceNet")
