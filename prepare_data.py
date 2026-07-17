"""
prepare_data.py
----------------
Downloads the real MovieLens ml-latest-small dataset (100,836 ratings
from 610 users on 9,724 movies) from a public GitHub mirror of the
official GroupLens data.

Run this once before recommender.py.
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/andres-alcala-gtz/movielens.git"
DATA_DIR = "data/movielens"


def download_dataset():
    if os.path.exists(DATA_DIR):
        print(f"'{DATA_DIR}' already exists, skipping download.")
        return

    os.makedirs("data", exist_ok=True)
    print(f"Cloning MovieLens dataset from {REPO_URL} ...")

    try:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, DATA_DIR], check=True)
    except FileNotFoundError:
        print("\nERROR: git is not installed or not on PATH.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: git clone failed: {e}")
        sys.exit(1)

    print("Done.")


if __name__ == "__main__":
    download_dataset()
