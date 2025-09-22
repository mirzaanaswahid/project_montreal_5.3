import os
import json
import glob
from typing import List, Dict, Any, Optional

import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import Point


WAYPOINTS_DIR = r"C:\code\baseline\assets\waypoints"
PLANNING_JSON_PATH = os.path.join(WAYPOINTS_DIR, "waypoints_planning.json")

# Optional: derive regions overlapped by waypoints
REGION_GEOJSON = r"C:\code\baseline\files\limites-administratives-agglomeration-nad83.geojson"
LANDCOVER_TIF = r"C:\code\baseline\files\landcover-2020-classification.tif"


def load_agent_files() -> List[Dict[str, Any]]:
    pattern = os.path.join(WAYPOINTS_DIR, "waypoints_agent__*.json")
    agents: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Ensure minimal structure
            mission = data.get("mission_info", {})
            uav_id = mission.get("uav_id") or os.path.splitext(os.path.basename(path))[0]
            waypoints = data.get("waypoints", [])
            agents.append({
                "uav_id": uav_id,
                "mission_info": mission,
                "waypoints": waypoints,
                "source_file": os.path.basename(path),
            })
        except Exception as e:
            print(f"[warn] failed to read {path}: {e}")
    return agents


def derive_regions_from_waypoints(agents: List[Dict[str, Any]]) -> List[str]:
    try:
        if not agents:
            return []
        # Use regions' native CRS as target for joining
        gdf_regions = gpd.read_file(REGION_GEOJSON)
        region_crs = gdf_regions.crs

        # Build points for all waypoints
        rows = []
        for ag in agents:
            for wp in ag.get("waypoints", []):
                x = wp.get("x"); y = wp.get("y")
                if x is None or y is None:
                    continue
                rows.append({
                    "uav_id": ag.get("uav_id"),
                    "geometry": Point(float(x), float(y))
                })
        if not rows:
            return []
        # We'll construct gdf_pts in candidate CRSs and project to region CRS before join
        def try_join(pts_crs) -> Optional[List[str]]:
            gdf_pts = gpd.GeoDataFrame(rows, geometry="geometry", crs=pts_crs)
            if gdf_pts.crs != region_crs:
                gdf_pts = gdf_pts.to_crs(region_crs)
            # Find a reasonable name column in the regions
            def choose_name_col(gdf: gpd.GeoDataFrame) -> str:
                for c in ["NOM","name","NOM_OFF","NOM_ABR","borough","arrond"]:
                    if c in gdf.columns:
                        return c
                for c in gdf.columns:
                    if gdf[c].dtype == object:
                        return c
                return "region"

            name_col = choose_name_col(gdf_regions)
            joined = gpd.sjoin(gdf_pts, gdf_regions[[name_col, "geometry"]], how="left", predicate="covered_by")
            names = (
                joined[name_col]
                .dropna()
                .astype(str)
                .map(lambda s: s.strip())
                .unique()
                .tolist()
            )
            return sorted(names) if names else None

        # Candidate waypoint CRSs to try
        candidates = []
        try:
            with rasterio.open(LANDCOVER_TIF) as ds:
                candidates.append(ds.crs)
        except Exception:
            pass
        from rasterio.crs import CRS
        for epsg in (32618, 26918):  # WGS84 UTM 18N, NAD83 UTM 18N
            try:
                candidates.append(CRS.from_epsg(epsg))
            except Exception:
                pass

        tried = set()
        for crs in candidates:
            if crs is None:
                continue
            s = str(crs)
            if s in tried:
                continue
            tried.add(s)
            names = try_join(crs)
            if names:
                return names
        # Last resort: assume same as regions
        names = try_join(region_crs)
        return names or []
    except Exception as e:
        print(f"[warn] failed to derive regions from waypoints: {e}")
        return []


def build_planning_json() -> Dict[str, Any]:
    agents = load_agent_files()
    selected_boroughs = derive_regions_from_waypoints(agents)

    plan: Dict[str, Any] = {
        "version": 1,
        "cluster_summary": {
            "selected_boroughs": selected_boroughs,
            "agent_count": len(agents),
        },
        "agents": agents,
    }
    return plan


def main():
    os.makedirs(WAYPOINTS_DIR, exist_ok=True)
    plan = build_planning_json()
    with open(PLANNING_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(f"Wrote planning JSON: {PLANNING_JSON_PATH}")
    print("Selected boroughs:", plan.get("cluster_summary", {}).get("selected_boroughs"))


if __name__ == "__main__":
    main()
