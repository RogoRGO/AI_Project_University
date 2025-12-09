"""
Face Recognition by Embedding Similarity
----------------------------------------

Steps:
1. Load FaceNet embeddings database (embeddings.npy + filenames.npy)
2. Load a new input image
3. Detect + crop face (using extract_face from utils)
4. Generate embedding
5. Compute cosine similarity with entire database
6. Return top match + similarity score

Usage example:

python -m src.recognize --image test.jpg \
       --embeddings results/embeddings.npy \
       --filenames results/filenames.npy
"""

import argparse
from pathlib import Path
from PIL import Image
import numpy as np

from src.utils import (
    load_image,
    extract_face,
    get_embedding,
    load_embeddings,
    cosine_similarity,
    top_k_similarity
)


def recognize_face(image_path: str, emb_path: str, fnames_path: str, top_k: int = 1):
    """
    Recognize a new face by embedding similarity.
    """

    # ---------------------------------------
    # 1. Load embeddings database
    # ---------------------------------------
    print("[Recognize] Loading embeddings database...")
    embeddings, filenames = load_embeddings(emb_path, fnames_path)

    # ---------------------------------------
    # 2. Load input image
    # ---------------------------------------
    print(f"[Recognize] Loading input image: {image_path}")
    img = load_image(image_path)

    # ---------------------------------------
    # 3. Detect + crop face
    # ---------------------------------------
    print("[Recognize] Detecting face...")
    face = extract_face(img)
    if face is None:
        print("[ERROR] No face detected in input image.")
        return None

    # ---------------------------------------
    # 4. Compute embedding for input face
    # ---------------------------------------
    print("[Recognize] Computing embedding...")
    query_emb = get_embedding(face)
    if query_emb is None:
        print("[ERROR] Could not compute embedding.")
        return None

    # ---------------------------------------
    # 5. Compute top-K similar faces
    # ---------------------------------------
    print("[Recognize] Comparing with database...")
    results = top_k_similarity(query_emb, embeddings, top_k=top_k)

    # results = list of (index, score)
    best_idx, best_score = results[0]

    matched_file = filenames[best_idx]

    print("\n=============================")
    print("      RECOGNITION RESULT     ")
    print("=============================\n")

    print(f"Best match file: {matched_file}")
    print(f"Similarity: {best_score * 100:.2f}%")

    if best_score > 0.75:
        print("Decision: ACCESS GRANTED ✓")
    else:
        print("Decision: ACCESS DENIED ✗")

    print("\nTop-K results:")
    for idx, score in results:
        print(f"{filenames[idx]}  --->  {score*100:.2f}%")

    return matched_file, best_score


def main():
    parser = argparse.ArgumentParser(description="Face Recognition by Embedding Similarity")
    parser.add_argument("--image", type=str, required=True, help="Image to recognize")
    parser.add_argument("--embeddings", type=str, default="results/embeddings.npy", help="Embeddings file")
    parser.add_argument("--filenames", type=str, default="results/filenames.npy", help="Filenames file")
    parser.add_argument("--top_k", type=int, default=1, help="Show top-K matches")

    args = parser.parse_args()

    recognize_face(args.image, args.embeddings, args.filenames, args.top_k)


if __name__ == "__main__":
    main()
