"""Root runner for train_autoencoder.py"""
import os
import sys

# Ensure root and src/ingestion are on sys.path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "ingestion"))

from train_autoencoder import main

if __name__ == "__main__":
    main()
