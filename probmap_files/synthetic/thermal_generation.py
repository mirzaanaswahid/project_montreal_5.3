# Consolidated copy of synthetic thermal generation for probmap
from __future__ import annotations
import os

# Reuse existing implementation by import path
from files.thermal_generation import (
    SyntheticGenConfig,
    ProbMapConfig,
    generate_synthetic_thermals,
    build_probability_map,
)

if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    GEOJSON = os.path.join(base, "files", "limites-administratives-agglomeration-nad83.geojson")
    LANDCOVER = os.path.join(base, "files", "landcover-2020-classification.tif")
    OUT_DIR = os.path.join(base, "probmap_files", "assets")
    os.makedirs(OUT_DIR, exist_ok=True)

    gen_cfg = SyntheticGenConfig(
        geojson_path=GEOJSON,
        land_cover_path=LANDCOVER,
        output_folder=OUT_DIR,
        output_filename="synthetic_thermal_data_20yr_landcover.csv",
        years=20,
    )
    csv_path = generate_synthetic_thermals(gen_cfg)

    prob_cfg = ProbMapConfig(
        csv_path=csv_path,
        geojson_path=GEOJSON,
        land_cover_path=LANDCOVER,
        output_folder=OUT_DIR,
        grid_resolution_m=100.0,
    )
    npy_path, meta_path = build_probability_map(prob_cfg)
    print("Synthetic and probmap assets in:", OUT_DIR)
