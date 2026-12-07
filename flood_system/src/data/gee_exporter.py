"""
Google Earth Engine (GEE) Fast Sentinel-1 SAR & Flood Mask Exporter
Integrated module for HydroScan AI.

Provides:
1. JavaScript Code Generator for GEE Code Editor (code.earthengine.google.com).
2. Python API Direct Fetcher (ee.Image.getDownloadURL).
3. Pre-configured regional presets (Bihar, Assam, Kerala, Odisha).
"""

import os
import io
import json
import zipfile
import logging
from pathlib import Path
from datetime import datetime

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Common Indian & Global Flood Study Presets
GEE_PRESETS = {
    "bihar": {
        "name": "Bihar (Gangetic & Kosi Plains)",
        "bbox": [85.0, 25.0, 85.5, 25.5],
        "date_start": "2024-07-01",
        "date_end": "2024-07-20",
        "desc": "Gangetic inundation zone with dense agricultural and rural settlement vulnerability."
    },
    "assam": {
        "name": "Assam (Brahmaputra Valley / Majuli)",
        "bbox": [93.8, 26.8, 94.4, 27.2],
        "date_start": "2020-07-10",
        "date_end": "2020-07-25",
        "desc": "Severe Brahmaputra river overflow affecting island communities and agricultural land."
    },
    "kerala": {
        "name": "Kerala (Periyar / Ernakulam Basin)",
        "bbox": [76.2, 10.0, 76.6, 10.3],
        "date_start": "2018-08-10",
        "date_end": "2018-08-20",
        "desc": "Historic August 2018 flood event impacting Urban, Agriculture, and Forest sectors."
    },
    "odisha": {
        "name": "Odisha (Mahanadi River Delta)",
        "bbox": [85.6, 19.9, 86.4, 20.5],
        "date_start": "2022-08-12",
        "date_end": "2022-08-24",
        "desc": "Coastal monsoon delta flooding across agricultural belts and estuarine regions."
    }
}


def generate_gee_javascript(bbox: list, date_start: str = "2024-07-01", date_end: str = "2024-07-20",
                            mode: str = "image", description: str = "Flooded_Area_S1_SAR") -> str:
    """
    Generate clean, production-ready Google Earth Engine JavaScript Code
    matching the user's study area and date range.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    center_lon = (min_lon + max_lon) / 2
    center_lat = (min_lat + max_lat) / 2

    if mode == "mask":
        return f"""// ==============================================================================
// 🌊 HydroScan AI — Google Earth Engine Fast Flood Mask Export
// Study Area: [{min_lon}, {min_lat}, {max_lon}, {max_lat}]
// Observation Window: {date_start} to {date_end}
// ==============================================================================

// 1. Define Area of Interest (AOI)
var aoi = ee.Geometry.Rectangle([{min_lon}, {min_lat}, {max_lon}, {max_lat}]);

Map.setCenter({center_lon}, {center_lat}, 11);
Map.addLayer(aoi, {{color: 'yellow'}}, 'Study Area Boundary', false);

// 2. Filter Sentinel-1 GRD SAR Collection (C-band SAR)
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi)
  .filterDate('{date_start}', '{date_end}')
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .select(['VV'])
  .mosaic()
  .clip(aoi);

// 3. Water Detection (Thresholding: Standing water exhibits low backscatter < -16 dB)
var waterThreshold = -16.0;
var floodMask = s1.select('VV').lt(waterThreshold).rename('flood_mask').toUint8();

// Visualize on Earth Engine Map
Map.addLayer(s1.select('VV'), {{min: -25, max: 0}}, 'Sentinel-1 SAR VV (dB)', false);
Map.addLayer(floodMask.updateMask(floodMask), {{palette: ['#2B7DD6']}}, 'Detected Flood Water (Mask)');

// 4. Fast GeoTIFF Export to Google Drive (Lightweight, ~5-15 MB instead of 1.5 GB raw archive)
Export.image.toDrive({{
  image: floodMask,
  description: '{description}_Mask',
  folder: 'HydroScan_Exports',
  fileNamePrefix: '{description}_mask',
  scale: 10,
  region: aoi,
  crs: 'EPSG:4326',
  fileFormat: 'GeoTIFF',
  maxPixels: 1e9
}});
"""
    else:
        return f"""// ==============================================================================
// 🌊 HydroScan AI — Google Earth Engine Fast Sentinel-1 SAR Imagery Export
// Study Area: [{min_lon}, {min_lat}, {max_lon}, {max_lat}]
// Observation Window: {date_start} to {date_end}
// ==============================================================================

// 1. Define Area of Interest (AOI)
var aoi = ee.Geometry.Rectangle([{min_lon}, {min_lat}, {max_lon}, {max_lat}]);

Map.setCenter({center_lon}, {center_lat}, 11);
Map.addLayer(aoi, {{color: 'yellow'}}, 'Study Area Boundary', false);

// 2. Filter Sentinel-1 GRD SAR Imagery (Dual-pol VV and VH)
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi)
  .filterDate('{date_start}', '{date_end}')
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .select(['VV', 'VH'])
  .mosaic()
  .clip(aoi);

// Visualize on Earth Engine Map (VV channel)
Map.addLayer(s1.select('VV'), {{min: -25, max: 0}}, 'Sentinel-1 SAR VV (dB)');

// 3. Fast Dual-Pol GeoTIFF Export to Google Drive (~10-25 MB cropped scene)
Export.image.toDrive({{
  image: s1,
  description: '{description}_SAR',
  folder: 'HydroScan_Exports',
  fileNamePrefix: '{description}_sar',
  scale: 10,
  region: aoi,
  crs: 'EPSG:4326',
  fileFormat: 'GeoTIFF',
  maxPixels: 1e9
}});
"""


def fetch_via_gee_python(bbox: list, date_start: str, date_end: str,
                         output_path: str, mode: str = "image") -> dict:
    """
    Directly fetch a cropped GeoTIFF using the Earth Engine Python API
    via ee.Image.getDownloadURL() if authorized.
    """
    import ee
    import requests

    try:
        ee.Initialize()
    except Exception as e:
        return {
            "success": False,
            "error": "Earth Engine is not authenticated on this machine. Run 'earthengine authenticate' in terminal or copy the generated GEE JavaScript into code.earthengine.google.com."
        }

    min_lon, min_lat, max_lon, max_lat = bbox
    aoi = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    s1 = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(aoi)
          .filterDate(date_start, date_end)
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
          .filter(ee.Filter.eq('instrumentMode', 'IW')))

    count = s1.size().getInfo()
    if count == 0:
        return {
            "success": False,
            "error": f"No Sentinel-1 SAR scenes found for coordinates {bbox} between {date_start} and {date_end}."
        }

    if mode == "mask":
        img = s1.select('VV').mosaic().clip(aoi).lt(-16.0).rename('flood_mask').toUint8()
    else:
        img = s1.select(['VV', 'VH']).mosaic().clip(aoi)

    url = img.getDownloadURL({
        'scale': 20,
        'crs': 'EPSG:4326',
        'region': aoi,
        'format': 'GEO_TIFF'
    })

    log.info(f"Downloading from GEE URL: {url}")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if resp.headers.get('Content-Type') == 'application/zip' or url.endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            tif_names = [n for n in z.namelist() if n.endswith('.tif')]
            if tif_names:
                with open(output_path, 'wb') as f:
                    f.write(z.read(tif_names[0]))
    else:
        with open(output_path, 'wb') as f:
            f.write(resp.content)

    return {
        "success": True,
        "output_path": output_path,
        "message": f"Successfully fetched GeoTIFF from Earth Engine ({round(os.path.getsize(output_path)/1024/1024, 2)} MB)"
    }
