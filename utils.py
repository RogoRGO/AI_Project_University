"""
Utility functions for:
 - loading images
 - listing images in a directory
 - extracting faces
 - generating embeddings
 - saving cropped faces
"""

from pathlib import Path
from PIL import Image
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1

# ---------------------------
# MODELS (global singletons)
# ---------------------------
mtcnn = MTCNN(image_size=160, margin=20)
resnet = InceptionResnetV1(pretrained='vggface2').eval()


# ---------------------------
# BASIC OPERATIONS
# ---------------------------
def load_image(path: str):
    """Load image from path into PIL format."""
    return Image.open(path).convert("RGB")


def list_image_files(directory: str):
    """
    Returns a list of .jpg/.jpeg/.png images in a folder.
    Used by preprocess.py.
    """
    exts = (".jpg", ".jpeg", ".png")
    directory = Path(directory)
    return [str(p) for p in directory.iterdir() if p.suffix.lower() in exts]


def save_cropped_face(face_img: Image.Image, out_path: str):
    """Save face crop as JPG."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    face_img.save(out_path, format="JPEG")


# ---------------------------
# FACE PROCESSING
# ---------------------------
def extract_face(img: Image.Image):
    """
    Detect, crop and return face as PIL.Image
    Output size expected: 160x160 RGB
    """
    # mtcnn(img) returns torch.Tensor normalized [-1,1]
    face_tensor = mtcnn(img)

    if face_tensor is None:
        return None

    # Convert tensor [-1,1] → [0,255] uint8
    face_np = (face_tensor.permute(1, 2, 0).detach().cpu().numpy() + 1) / 2
    face_np = (face_np * 255).astype("uint8")

    face_img = Image.fromarray(face_np)

    return face_img


# ---------------------------
# EMBEDDING
# ---------------------------
def get_embedding(face_img: Image.Image):
    """
    Generate 512-d embedding from a cropped 160x160 face using FaceNet.
    This version does NOT use mtcnn.face_align(), because the face is already aligned.
    """

    # Convert PIL image to numpy
    face_np = np.array(face_img).astype("float32") / 255.0   # normalize [0,1]

    # Normalize using mean & std from facenet (official preprocessing)
    face_np = (face_np - 0.5) / 0.5   # normalize [-1, 1]

    # Convert HWC → CHW
    face_np = np.transpose(face_np, (0, 1, 2))       # error fix removed
    face_np = np.transpose(face_np, (2, 0, 1))       # CHW

    # Convert to tensor
    import torch
    face_tensor = torch.tensor(face_np).unsqueeze(0)

    with torch.no_grad():
        emb = resnet(face_tensor).numpy()[0]

    return emb


# ---------------------------
# EMBEDDING DATABASE HELPERS
# ---------------------------
def load_embeddings(emb_path: str, fnames_path: str):
    """Load .npy saved embeddings and filenames."""
    embeddings = np.load(emb_path)
    filenames = np.load(fnames_path)
    return embeddings, filenames


def cosine_similarity(a, b):
    """Cosine similarity between 2 numpy vectors."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.dot(a, b))


def top_k_similarity(query_emb, gallery_embs, top_k=5):
    """
    Returns top-K most similar embeddings:
       [(index, cosine_score), ...]
    """
    scores = []
    for i, g in enumerate(gallery_embs):
        score = cosine_similarity(query_emb, g)
        scores.append((i, score))

    # sort desc by similarity
    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:top_k]

# ---------------------------
# SAVE EMBEDDINGS
# ---------------------------
def save_embeddings(embeddings, filenames, emb_path, fnames_path):
    """
    Save embeddings and filenames into .npy files.
    """
    np.save(emb_path, embeddings)
    np.save(fnames_path, filenames)
    print(f"[Embeddings] Saved embeddings to: {emb_path}")
    print(f"[Embeddings] Saved filenames to: {fnames_path}")