"""Root runner for prepare_data.py"""
import os
import sys

# Ensure root and src/ingestion are on sys.path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "ingestion"))

from prepare_data import main

if __name__ == "__main__":
    main()
