---
title: HydroScan
emoji: 🌊
colorFrom: teal
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🌊 HydroScan — Satellite Flood Intelligence & Citizen Rescue Portal

> **See through storms. Respond faster, together.**  
> An end-to-end flood inundation mapping, multi-temporal satellite radar analytics, and community emergency response platform powered by **Copernicus Sentinel-1/2**, **Deep Learning (U-Net)**, **ESA WorldCover 10m**, and **OpenStreetMap**.

---

## ✨ Key Features

### 🌐 Public Citizen Portals
* **`/` — About & Overview**: Introduces HydroScan's 4-stage Earth-observation-to-rescue workflow and routes citizens and responders to the right portal.
* **`/help` — Citizen Emergency Help Center (SOS)**:
  * Report **1. Need for Medical Help**, **2. Stuck in the Flood**, or **3. Need Safe Shelter Area Nearby**.
  * Capture **exact GPS coordinates** via browser geolocation or **click directly on the Leaflet map**.
* **`/shelters` — Safe Shelters & School/College Locator**:
  * **Auto-Discover Nearby Schools & Colleges** around any GPS coordinate using OpenStreetMap's Photon API.
  * **Find Nearest Safe Shelter** with Haversine distance calculation and live route line on the map.
  * **Mark New Shelters** (Schools, Colleges, Community Halls, Relief Camps) with capacity and available facilities.

### 🛡️ Admin Operations Panel (`/admin`)
* **Situational GIS & Analytics**: Interactive Leaflet flood-extent maps, land-cover impact charts, and severity scoring.
* **Multi-Temporal Satellite Radar Lab**: Compare **Before Baseline**, **During Peak Crisis** (blue floodwater surge + land-cover outlines), **After Recession**, and **Change Transition** layers.
* **Ingestion & Assessment**: Upload GeoTIFF satellite imagery or masks, run U-Net segmentation, overlay **ESA WorldCover 10m** classes, and export printable **PDF situation dossiers**.
* **Crisis Records Archive**: Search, filter, inspect, and manage historical flood assessments.
* **SOS Dispatch & Shelter Management**: Monitor incoming citizen SOS reports, focus them on the map, and update status (`Active` → `Dispatched` → `Resolved`).

---

## 🗂️ Project Structure

```text
MainProject/
├── .gitignore
├── README.md
└── flood_system/
    ├── config.yaml              # Paths, model, GEE, and Flask settings
    ├── requirements.txt         # Python dependencies
    ├── run.py                   # Master CLI & Flask server launcher
    ├── check_gee_auth.py        # Google Earth Engine auth verification
    ├── setup_dataset.py         # Dataset setup helper
    └── src/
        ├── assessment/          # Multi-sector flood impact & risk scoring
        ├── data/                # Sentinel download, preprocess & GEE multi-temporal
        ├── gis/                 # ESA WorldCover overlay & Leaflet map generator
        ├── model/               # U-Net architecture, dataset, training & inference
        ├── reports/             # ReportLab PDF dossier generator
        └── webapp/
            ├── app.py           # Flask REST API & page routes (/, /help, /shelters, /admin)
            └── templates/       # home.html, help.html, shelters.html, index.html
```

---

## 🚀 Quick Start (Windows / VS Code)

1. **Open the workspace** (`MainProject`) in VS Code and select the Python interpreter:
   `flood_system\venv\Scripts\python.exe`

2. **Activate the virtual environment** in the terminal:
   ```powershell
   cd flood_system
   .\venv\Scripts\Activate.ps1
   ```

3. **Start the Web Portal**:
   ```powershell
   python run.py --serve
   ```
   Then open:
   * **Home / About**: `http://localhost:5000/`
   * **Emergency Help Center (SOS)**: `http://localhost:5000/help`
   * **Safe Shelters Locator**: `http://localhost:5000/shelters`
   * **Admin Operations Panel**: `http://localhost:5000/admin`

---

## 🛠️ CLI Pipeline Commands

From inside `flood_system/`:

```powershell
# Run AI inference + impact assessment on a satellite image
python run.py --infer --image path/to/image.tif --event_id event_001

# Run assessment directly on an existing flood mask
python run.py --infer --mask data/masks/flood_mask.tif --event_id event_001

# Run a live Google Earth Engine before/during/after flood event
python check_gee_auth.py
python run.py --gee_event --bbox MIN_LON MIN_LAT MAX_LON MAX_LAT --during YYYY-MM-DD

# Train segmentation model or run full end-to-end pipeline
python run.py --train
python run.py --full
```

---

## 🧰 Tech Stack
* **AI & Remote Sensing**: TensorFlow / Keras (U-Net), Rasterio, Sentinel-1 SAR, Sentinel-2, Google Earth Engine
* **GIS & Mapping**: GeoPandas, Shapely, Leaflet.js, Esri & OpenStreetMap Basemaps, Photon API
* **Backend & Reporting**: Flask, ReportLab (PDF), PyYAML
* **Frontend**: HTML5, CSS3, Chart.js
