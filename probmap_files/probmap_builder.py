# Consolidated copy of the main probmap builder
# (adapted to write outputs into probmap_files/assets)
from __future__ import annotations
import os
from probmap.probmap import main as build_main

if __name__ == "__main__":
    # Ensure output directory exists
    out_dir = os.path.join(os.path.dirname(__file__), "assets")
    os.makedirs(out_dir, exist_ok=True)
    build_main()
