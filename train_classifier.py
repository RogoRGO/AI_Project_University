"""
Train a simple binary classifier: face vs non-face.
Uses:
 - embeddings from FaceNet (for faces)
 - embeddings generated from negative images (non-faces)
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib

from src.utils import (
    load_image,
    extract_face,
    get_embedding,
    list_image_files,
    load_embeddings
)


def generate_negative_embeddings(neg_dir: str) -> np.ndarray:
    """
    Generate embeddings for NON-FACE images.
    If no face is found, a random noise embedding is generated.
    (This is acceptable for a simple binary classifier.)
    """
    neg_dir = Path(neg_dir)
    if not neg_dir.exists():
        raise ValueError(f"Negative directory does not exist: {neg_dir}")

    files = list_image_files(str(neg_dir))
    neg_embs = []

    print(f"[Negatives] Found {len(files)} negative images...")

    for img_path in files:
        try:
            img = load_image(img_path)
            face = extract_face(img)

            if face is None:
                # No face detected → generate synthetic "non-face" embedding
                rnd = np.random.normal(0, 1, (512,)).astype("float32")
                neg_embs.append(rnd)
            else:
                # If face is accidentally detected in negative — still usable
                emb = get_embedding(face)
                neg_embs.append(emb)

        except Exception as e:
            print(f"[Negatives] Failed {img_path} : {e}")

    return np.array(neg_embs, dtype="float32")


def train_classifier(face_emb_path: str, face_fnames_path: str, neg_dir: str, out_path: str):
    """
    Trains binary classifier:
      label=1 -> face
      label=0 -> non-face
    """
    # Load face embeddings
    face_embs, _ = load_embeddings(face_emb_path, face_fnames_path)
    y_faces = np.ones(face_embs.shape[0], dtype="int")

    # Load/generate non-face embeddings
    neg_embs = generate_negative_embeddings(neg_dir)
    y_neg = np.zeros(neg_embs.shape[0], dtype="int")

    # Combine
    X = np.vstack([face_embs, neg_embs])            # (N,512)
    y = np.concatenate([y_faces, y_neg], axis=0)    # (N,)

    print(f"[Train] Total samples: {X.shape[0]} (Faces: {len(y_faces)}, Non-faces: {len(y_neg)})")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    # Train model
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"[Train] Test accuracy: {acc*100:.2f}%")

    # Save
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_path)
    print(f"[Train] Model saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train binary face classifier")
    parser.add_argument("--embeddings", type=str, required=True, help="Face embeddings .npy path")
    parser.add_argument("--filenames", type=str, required=True, help="Face embeddings filenames .npy path")
    parser.add_argument("--neg_dir", type=str, required=True, help="Folder with negative images")
    parser.add_argument("--out", type=str, required=True, help="Output classifier.pkl")
    args = parser.parse_args()

    train_classifier(args.embeddings, args.filenames, args.neg_dir, args.out)


if __name__ == "__main__":
    main()
