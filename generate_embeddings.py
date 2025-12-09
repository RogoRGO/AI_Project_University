"""
Generate 512-d embeddings using FaceNet (InceptionResnetV1)
"""

import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image

from src.utils import load_image, get_embedding, list_image_files, save_embeddings


def generate_embeddings(input_dir, out_embeddings, out_fnames):
    input_dir = Path(input_dir)

    image_paths = list_image_files(str(input_dir))
    print(f"[Embeddings] Found {len(image_paths)} cropped faces.")

    all_embeddings = []
    all_filenames = []

    for img_path in tqdm(image_paths, desc="Embedding"):
        try:
            img = load_image(img_path)

            emb = get_embedding(img)
            if emb is None:
                continue

            all_embeddings.append(emb)
            all_filenames.append(Path(img_path).name)

        except Exception as e:
            continue

    all_embeddings = np.array(all_embeddings)
    all_filenames = np.array(all_filenames)

    save_embeddings(all_embeddings, all_filenames, out_embeddings, out_fnames)

    print("\n[Embeddings Completed]")
    print(f"  Total embeddings: {len(all_embeddings)}")
    print(f"  Saved to: {out_embeddings}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--out_embeddings", type=str, required=True)
    parser.add_argument("--out_fnames", type=str, required=True)
    args = parser.parse_args()

    generate_embeddings(args.input_dir, args.out_embeddings, args.out_fnames)


if __name__ == "__main__":
    main()