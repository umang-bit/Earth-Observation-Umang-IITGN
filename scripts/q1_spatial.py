import os
import math
import geopandas as gpd
import pandas as pd
from shapely.geometry import box, Point
import matplotlib.pyplot as plt
from shapely.ops import unary_union

# -------------------------------------------------------------------
# Directory setup
# -------------------------------------------------------------------
DATA_DIR = "data"
OUT_DIR = "visualisations"
DS_DIR = "dataset"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DS_DIR, exist_ok=True)

# -------------------------------------------------------------------
# File paths
# -------------------------------------------------------------------
region_geojson = os.path.join(DATA_DIR, "delhi_ncr_region.geojson")
airshed_geojson = os.path.join(DATA_DIR, "delhi_airshed.geojson")
rgb_folder = os.path.join(DATA_DIR, "rgb")

# -------------------------------------------------------------------
# 1) Load region shapefile
# -------------------------------------------------------------------
region = gpd.read_file(region_geojson)
print("Region CRS:", region.crs)

# Reproject to metric CRS (UTM Zone 44N) for accurate grid creation
target_crs = "EPSG:32644"
region_m = region.to_crs(target_crs)

# -------------------------------------------------------------------
# 2) Create 60 km x 60 km grid covering region bounds
# -------------------------------------------------------------------
minx, miny, maxx, maxy = region_m.total_bounds
size_km = 60_000  # 60 km in meters

# Expand bounds to align grid cleanly
minx = math.floor(minx / size_km) * size_km
miny = math.floor(miny / size_km) * size_km
maxx = math.ceil(maxx / size_km) * size_km
maxy = math.ceil(maxy / size_km) * size_km

grid_cells = []
centers = []
corners = []

x = minx
while x < maxx:
    y = miny
    while y < maxy:
        cell = box(x, y, x + size_km, y + size_km)
        grid_cells.append(cell)
        cx, cy = x + size_km / 2.0, y + size_km / 2.0
        centers.append(Point(cx, cy))
        corners.append([(x, y), (x + size_km, y), (x + size_km, y + size_km), (x, y + size_km)])
        y += size_km
    x += size_km

grid_gdf = gpd.GeoDataFrame({"geometry": grid_cells}, crs=target_crs)

# -------------------------------------------------------------------
# 3) Clip grid to region extent
# -------------------------------------------------------------------
region_union = unary_union(region_m.geometry)
grid_gdf["intersects"] = grid_gdf.geometry.intersects(region_union)
grid_gdf = grid_gdf[grid_gdf["intersects"]].reset_index(drop=True)

# -------------------------------------------------------------------
# 4) Read image coordinates from filenames (e.g., "28.2056_76.8558.png")
# -------------------------------------------------------------------
rows = []
for f in os.listdir(rgb_folder):
    if not f.lower().endswith((".png", ".jpg", ".jpeg")):
        continue
    try:
        lat_str, lon_str = f.replace(".png", "").replace(".jpg", "").replace(".jpeg", "").split("_")
        lat, lon = float(lat_str), float(lon_str)
        rows.append({"image_name": f, "latitude": lat, "longitude": lon})
    except Exception as e:
        print(f"Skipping file {f}: {e}")

if not rows:
    raise RuntimeError("No valid image filenames found with pattern lat_lon.png")

pts = pd.DataFrame(rows)
pts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.longitude, pts.latitude), crs="EPSG:4326")
pts_m = pts.to_crs(target_crs)

# -------------------------------------------------------------------
# 5) Create initial plot with grid and all points
# -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 10))
region.to_crs(target_crs).boundary.plot(ax=ax, edgecolor="black", linewidth=1, label="Delhi NCR")
grid_gdf.boundary.plot(ax=ax, color="grey", linewidth=0.7)
centers_gdf = gpd.GeoDataFrame(geometry=centers, crs=target_crs)
centers_gdf.plot(ax=ax, color="red", markersize=6, label="Grid Centers")
pts_m.plot(ax=ax, color="blue", markersize=5, label="Image Points")
ax.set_title("60×60 km Grid (EPSG:32644) and Image Points")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "q1_grid.png"), dpi=200, bbox_inches="tight")
plt.close()
print("Initial grid visualization saved to visualisations/q1_grid.png")

# -------------------------------------------------------------------
# 6) Filter points that fall inside any selected grid cells
# -------------------------------------------------------------------
grid_union = unary_union(grid_gdf.geometry)
pts_m["in_grid"] = pts_m.geometry.within(grid_union)

before = len(pts_m)
after = pts_m["in_grid"].sum()
print(f"Images before filtering: {before}")
print(f"Images inside 60×60 km grid: {after}")

# Save filtered results for next tasks
filtered = pts_m[pts_m["in_grid"]].copy()
filtered_output_path = os.path.join(DS_DIR, "filtered_image_coords.csv")
filtered[["image_name", "latitude", "longitude"]].to_csv(filtered_output_path, index=False)
print(f"Filtered coordinates saved to {filtered_output_path}")

# -------------------------------------------------------------------
# 7) Visualization of filtered vs unfiltered points
# -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 10))
region.to_crs(target_crs).boundary.plot(ax=ax, edgecolor="black", linewidth=1, label="Delhi NCR")
grid_gdf.boundary.plot(ax=ax, color="grey", linewidth=0.7)
pts_m.plot(ax=ax, color="lightgrey", markersize=5, label="Outside grid")
filtered.plot(ax=ax, color="red", markersize=8, label="Inside grid")
ax.set_title("Filtered Image Points within 60×60 km Grid")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "q1_filtered_points.png"), dpi=300, bbox_inches="tight")
plt.show()

print("Filtered visualization saved to visualisations/q1_filtered_points.png")
print("Q1 complete: Spatial Reasoning & Data Filtering finished successfully.")
