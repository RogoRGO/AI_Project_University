"""
Inference script:
 - Takes an input image
 - Detects face
 - Gets 512-d embedding
 - Compares with CelebA embeddings (cosine similarity)
 - Runs binary classifier (face vs non-face)
 - Prints summary
"""

import argparse
from pathlib import Path
import numpy as np
import joblib
from PIL import Image

from src.utils import (
    load_image,
    extract_face,
    get_embedding,
    load_embeddings,
    top_k_similarity
)


def classify_image(
    image_path: str,
    emb_path: str,
    fnames_path: str,
    classifier_path: str,
    top_k: int = 5
):
    """
    Full inference pipeline.
    """

    # --- Load image ---
    print(f"[Inference] Loading image: {image_path}")
    img = load_image(image_path)

    # --- Extract face ---
    face = extract_face(img)
    if face is None:
        print("[Inference] No face detected.")
        return {
            "face_detected": False,
            "similarity": 0.0,
            "top_matches": [],
            "is_human": False,
        }

    # --- Get embedding ---
    query_emb = get_embedding(face)

    # --- Load CelebA embeddings ---
    print("[Inference] Loading embeddings database...")
    gallery_embs, gallery_fnames = load_embeddings(emb_path, fnames_path)

    # --- Similarity search ---
    top_matches = top_k_similarity(query_emb, gallery_embs, top_k=top_k)

    if len(top_matches) > 0:
        best_idx, best_score = top_matches[0]
        percent_similarity = (best_score + 1) / 2 * 100   # normalize [-1,1] → [0,100]
    else:
        percent_similarity = 0.0

    # --- Classifier ---
    print("[Inference] Loading classifier...")
    clf = joblib.load(classifier_path)

    pred = clf.predict([query_emb])[0]
    is_human = bool(pred == 1)

    # --- Print summary ---
    print("\n========= RESULT =========")
    print(f"Face detected:       YES")
    print(f"Similarity (0-100%): {percent_similarity:.2f}%")
    print(f"Human detected:      {'YES' if is_human else 'NO'}")
    print(f"Top-{top_k} matches:")

    for idx, score in top_matches:
        # Map similarity [-1,1] → [0,100]
        sim_score = (score + 1) / 2 * 100
        print(f"  {gallery_fnames[idx]} : {sim_score:.2f}%")

    print("==========================\n")

    # --- Return structured response ---
    return {
        "face_detected": True,
        "similarity": percent_similarity,
        "top_matches": [
            {"filename": gallery_fnames[idx], "score": (score + 1) / 2 * 100}
            for idx, score in top_matches
        ],
        "is_human": is_human,
    }


def main():
    parser = argparse.ArgumentParser(description="Face recognition / similarity inference")
    parser.add_argument("--image", type=str, required=True, help="Query image")
    parser.add_argument("--embeddings", type=str, required=True, help="Path to embeddings.npy")
    parser.add_argument("--filenames", type=str, required=True, help="Path to filenames.npy")
    parser.add_argument("--classifier", type=str, required=True, help="Path to classifier.pkl")
    parser.add_argument("--topk", type=int, default=5, help="Top-K similarity to display")
    args = parser.parse_args()

    classify_image(
        image_path=args.image,
        emb_path=args.embeddings,
        fnames_path=args.filenames,
        classifier_path=args.classifier,
        top_k=args.topk
    )


if __name__ == "__main__":
    main()
