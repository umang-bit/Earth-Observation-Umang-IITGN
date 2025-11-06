# 🌍 Earth Observation – Delhi Airshed Analysis
### AI-based Land Use and Land Cover Classification

This project is part of **Scenario 1: Earth Observation** from IIT Gandhinagar’s Sustainability Lab assignment.  
It implements an end-to-end AI workflow for land-cover mapping over the **Delhi Airshed** using Sentinel-2 satellite imagery.

---

## 📌 Project Overview
The Ministry of Environment commissioned an AI-based audit to identify **land use patterns and pollution sources**.  
We used:
- Sentinel-2 RGB patches (128×128 pixels, 10m resolution)
- ESA WorldCover 2021 (`land_cover.tif`)
- Delhi-NCR shapefile for spatial referencing (EPSG:4326)

The pipeline involves:
1. Spatial gridding and image filtering  
2. Land-cover label extraction and dataset preparation  
3. CNN-based classification and evaluation  

---

## 🧩 Tasks Implemented

### **Q1. Spatial Reasoning & Data Filtering**
- Plotted Delhi-NCR shapefile and overlaid a **60×60 km grid**
- Marked corners and centers of each grid cell
- Filtered image patches by geographic coordinates
- Counted number of images before and after filtering
- Visualized results in `q1_grid.png`

### **Q2. Label Construction & Dataset Preparation**
- Extracted **128×128 patches** from ESA WorldCover raster
- Assigned labels based on **mode (dominant) class**
- Handled mixed-class and no-data pixels gracefully
- Performed a **60/40 train-test split**
- Visualized class distribution (`class_distribution.png`)

### **Q3. Model Training & Evaluation**
- Trained a **ResNet-18** CNN on Sentinel-2 RGB patches
- Used **CrossEntropyLoss + Adam optimizer**
- Tracked metrics using `torchmetrics`
- Evaluated:
  - Custom F1 implementation  
  - TorchMetrics F1Score  
- Generated:
  - `loss_curve.png`  
  - `metrics_curve.png`  
  - `confusion_matrix.png`  
  - Correct & incorrect predictions visualization

---

## 📈 Results Summary
| Metric | Value |
|--------|--------|
| Validation Accuracy | **92.8%** |
| TorchMetrics F1 Score | **0.9284** |
| Custom Macro F1 Score | **0.5252** |

Model shows strong generalization for major land-cover types (e.g., Built-up, Cropland)  
with moderate confusion in similar vegetation-related classes.

---

## 🧠 Tools & Libraries
- Python 3.10  
- GeoPandas, Rasterio, Shapely  
- PyTorch, TorchVision, TorchMetrics  
- Matplotlib, NumPy, Pandas  
- geemap / folium for map visualization  

---

## 🧑‍💻 Author
**Umang Tiwari**  
Final Year B.Tech – Computer Science and Engineering  
National Institute of Technology, Rourkela  

Submitted to  
**Prof. Nipun Batra**, Sustainability Lab,  
**Indian Institute of Technology Gandhinagar**

---

## 📂 Repository Structure
data/ → Input shapefiles and sample data
dataset/ → Processed labeled data and splits
scripts/ → Python scripts for each task
models/ → Saved trained weights (if needed)
visualisations/ → Plots and output figures
report.pdf → Complete project report
requirements.txt → Dependency list


---

## ⚙️ Usage
To run the project:
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # (Windows)

# Install dependencies
pip install -r requirements.txt

# Run tasks
python scripts/q1_spatial.py
python scripts/q2_label_construction.py
python scripts/q3_train_model.py