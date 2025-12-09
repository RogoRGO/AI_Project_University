"""
Preprocess CelebA images:
 - Load images from input_dir
 - Detect + crop face using MTCNN (from utils.py)
 - Save cropped 160x160 images into out_dir
"""

import argparse
from pathlib import Path
from tqdm import tqdm

from src.utils import load_image, extract_face, save_cropped_face, list_image_files


def preprocess_dataset(input_dir: str, out_dir: str, size: int = 160):
    """
    Processes all images in input_dir:
      - Detect face with MTCNN
      - Crop to 160x160
      - Save to out_dir
    """

    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_files = list_image_files(str(input_dir))

    print(f"[Preprocess] Found {len(image_files)} images in {input_dir}")

    success = 0
    failed = 0

    for img_path in tqdm(image_files, desc="Processing images"):
        try:
            img = load_image(img_path)

            # --- DETECT + CROP FACE ---
            face = extract_face(img)

            if face is None:
                failed += 1
                continue

            # Output path
            filename = Path(img_path).name
            out_path = out_dir / filename

            # --- SAVE CROPPED FACE ---
            save_cropped_face(face, str(out_path))
            success += 1

        except Exception as e:
            failed += 1
            continue

    print(f"\n[Preprocess Completed]")
    print(f"  Successful crops: {success}")
    print(f"  Failed detections: {failed}")
    print(f"  Output saved in: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Face preprocessing using MTCNN")
    parser.add_argument("--input_dir", type=str, required=True, help="Folder with raw images")
    parser.add_argument("--out_dir", type=str, required=True, help="Save cropped faces here")
    parser.add_argument("--size", type=int, default=160, help="Output face size (default: 160)")
    args = parser.parse_args()

    preprocess_dataset(args.input_dir, args.out_dir, args.size)


if __name__ == "__main__":
    main()
