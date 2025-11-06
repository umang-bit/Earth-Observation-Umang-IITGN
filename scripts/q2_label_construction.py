# scripts/q2_label_construction.py
import os
from collections import Counter
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

DATA_DIR = "data"
DS_DIR = "dataset"
OUT_DIR = "visualisations"
os.makedirs(DS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

FILTERED_CSV = os.path.join(DS_DIR, "filtered_image_coords.csv")
RASTER_PATH = os.path.join(DATA_DIR, "worldcover_bbox_delhi_ncr_2021.tif")

PATCH_PIXELS = 128  # patch size (pixels)
HALF = PATCH_PIXELS // 2

# ESA code -> human-readable label (adjust if your raster uses different legend)
ESA_TO_LABEL = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare/sparse vegetation",
    70: "Snow/Ice",
    80: "Water",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen"
}

if not os.path.exists(FILTERED_CSV):
    raise FileNotFoundError(f"Filtered coordinates not found: {FILTERED_CSV}. Run Q1 first.")

if not os.path.exists(RASTER_PATH):
    raise FileNotFoundError(f"Raster not found: {RASTER_PATH}")

df_pts = pd.read_csv(FILTERED_CSV)
if df_pts.empty:
    raise RuntimeError("filtered_image_coords.csv is empty.")

results = []

with rasterio.open(RASTER_PATH) as src:
    raster_crs = src.crs
    raster_transform = src.transform
    nodata = src.nodata
    width = src.width
    height = src.height

    # We'll assume input coords are EPSG:4326 (lon, lat). If they are in a different CRS, change src_crs below.
    src_crs = "EPSG:4326"
    dst_crs = raster_crs.to_string() if raster_crs is not None else src_crs

    # Prepare lists of lon/lat to transform in one batch (more efficient)
    lons = df_pts["longitude"].tolist()
    lats = df_pts["latitude"].tolist()

    # Transform input coords to raster CRS (x, y arrays)
    xs, ys = transform(src_crs, dst_crs, lons, lats)

    for idx, row in df_pts.iterrows():
        img_name = row["image_name"]
        lon = row["longitude"]
        lat = row["latitude"]
        x = xs[idx]
        y = ys[idx]

        # Convert x,y to integer row/col in raster
        try:
            row_idx, col_idx = src.index(x, y)  # returns (row, col) as integers
        except Exception:
            # If point outside raster, mark and continue
            results.append({
                "image_name": img_name,
                "latitude": lat,
                "longitude": lon,
                "esa_class_code": None,
                "land_cover_label": None,
                "nodata_frac": 1.0,
                "majority_frac": 0.0,
                "note": "outside_raster"
            })
            continue

        # compute window boundaries (clamped to raster bounds)
        col_start = max(0, col_idx - HALF)
        row_start = max(0, row_idx - HALF)
        col_end = min(width, col_idx + HALF)
        row_end = min(height, row_idx + HALF)

        w = col_end - col_start
        h = row_end - row_start

        if w <= 0 or h <= 0:
            results.append({
                "image_name": img_name,
                "latitude": lat,
                "longitude": lon,
                "esa_class_code": None,
                "land_cover_label": None,
                "nodata_frac": 1.0,
                "majority_frac": 0.0,
                "note": "window_outside"
            })
            continue

        window = Window(col_start, row_start, w, h)
        patch = src.read(1, window=window)  # single-band raster with class codes

        # handle nodata
        if nodata is not None:
            valid_mask = patch != nodata
            valid_vals = patch[valid_mask]
            nodata_frac = 1.0 - (valid_vals.size / float(PATCH_PIXELS * PATCH_PIXELS))
        else:
            valid_vals = patch.flatten()
            nodata_frac = 0.0

        if valid_vals.size == 0:
            results.append({
                "image_name": img_name,
                "latitude": lat,
                "longitude": lon,
                "esa_class_code": None,
                "land_cover_label": None,
                "nodata_frac": float(nodata_frac),
                "majority_frac": 0.0,
                "note": "no_valid_pixels"
            })
            continue

        # compute counts and mode
        counts = Counter(valid_vals.tolist())
        top_class, top_count = counts.most_common(1)[0]
        majority_frac = top_count / float(valid_vals.size)

        class_code = int(top_class)
        class_label = ESA_TO_LABEL.get(class_code, f"code_{class_code}")

        results.append({
            "image_name": img_name,
            "latitude": lat,
            "longitude": lon,
            "esa_class_code": class_code,
            "land_cover_label": class_label,
            "nodata_frac": float(nodata_frac),
            "majority_frac": float(majority_frac),
            "note": ""
        })

# Save results to CSV
df_labels = pd.DataFrame(results)
labeled_csv = os.path.join(DS_DIR, "labeled_dataset.csv")
df_labels.to_csv(labeled_csv, index=False)
print(f"Saved labeled dataset to {labeled_csv}")

# Filter out unlabeled rows for train/test split
df_valid = df_labels.dropna(subset=["esa_class_code"]).copy()
if df_valid.empty:
    raise RuntimeError("No valid labeled images found. Check raster alignment and filtered_image_coords.csv.")

# 60/40 train-test split; try to stratify by land_cover_label
try:
    train_df, test_df = train_test_split(df_valid, test_size=0.4, random_state=42, stratify=df_valid["land_cover_label"])
except Exception:
    # fallback to random split if stratify fails (e.g., too few samples per class)
    train_df, test_df = train_test_split(df_valid, test_size=0.4, random_state=42, stratify=None)

train_path = os.path.join(DS_DIR, "train.csv")
test_path = os.path.join(DS_DIR, "test.csv")
train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
print(f"Saved train ({len(train_df)}) and test ({len(test_df)}) splits to dataset/")

# Visualize class distribution
fig, ax = plt.subplots(figsize=(8, 5))
counts = df_valid["land_cover_label"].value_counts()
counts.plot(kind="bar", ax=ax)
ax.set_title("Class distribution (labeled images)")
ax.set_ylabel("Number of images")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plot_path = os.path.join(OUT_DIR, "class_distribution.png")
plt.savefig(plot_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved class distribution plot to {plot_path}")
