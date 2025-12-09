# src/test_pipeline.py
"""
End-to-end test:
 - Preprocess 10 images
 - Generate embeddings
 - Train classifier on small subset
 - Run inference on sample image
"""

import os
from pathlib import Path

def run_test():
    print("\n=== PREPROCESS (10 images) ===")
    os.system("python -m src.preprocess --input_dir data/celeba_raw/img_align_celeba --out_dir data_processed/faces_test")

    print("\n=== EMBEDDINGS ===")
    os.system("python -m src.generate_embeddings --input_dir data_processed/faces_test --out_embeddings results/emb_test.npy --out_fnames results/fnames_test.npy")

    print("\n=== TRAIN CLASSIFIER (small test) ===")
    os.system("python -m src.train_classifier --embeddings results/emb_test.npy --filenames results/fnames_test.npy --neg_dir data/negatives --out results/clf_test.pkl")

    print("\n=== INFERENCE ===")
    os.system("python -m src.inference --image test.jpg --embeddings results/emb_test.npy --filenames results/fnames_test.npy --classifier results/clf_test.pkl --topk 3")

if __name__ == "__main__":
    run_test()
