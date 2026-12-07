"""
Phase 1 — Satellite data downloader
Uses Copernicus Data Space Ecosystem (CDSE)
Register free at: https://dataspace.copernicus.eu/
"""

import os
import json
import requests
import yaml
from pathlib import Path
from dotenv import load_dotenv
import logging

load_dotenv()

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CDSE_TOKEN_URL    = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_SEARCH_URL   = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def get_cdse_token(username: str, password: str) -> str:
    """Get a fresh access token from CDSE."""
    resp = requests.post(CDSE_TOKEN_URL, data={
        "client_id":  "cdse-public",
        "username":   username,
        "password":   password,
        "grant_type": "password",
    })
    if resp.status_code != 200:
        raise RuntimeError(
            f"CDSE login failed ({resp.status_code}). "
            "Register at https://dataspace.copernicus.eu/\n"
            f"Response: {resp.text[:200]}"
        )
    token = resp.json()["access_token"]
    log.info("CDSE authentication successful.")
    return token


def search_products(
    token: str,
    bbox: list,
    start_date: str,
    end_date: str,
    collection: str,
    product_type: str,
    cloud_max: int = 20,
    max_results: int = 5,
) -> list:
    min_lon, min_lat, max_lon, max_lat = bbox
    footprint = (
        f"POLYGON(({min_lon} {min_lat},{max_lon} {min_lat},"
        f"{max_lon} {max_lat},{min_lon} {max_lat},{min_lon} {min_lat}))"
    )

    filters = [
        f"Collection/Name eq '{collection}'",
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' "
        f"and att/OData.CSC.StringAttribute/Value eq '{product_type}')",
        f"OData.CSC.Intersects(area=geography'SRID=4326;{footprint}')",
        f"ContentDate/Start gt {start_date}T00:00:00.000Z",
        f"ContentDate/Start lt {end_date}T23:59:59.000Z",
    ]

    if collection == "SENTINEL-2":
        filters.append(
            f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' "
            f"and att/OData.CSC.DoubleAttribute/Value lt {cloud_max}.00)"
        )

    params = {
        "$filter":  " and ".join(filters),
        "$orderby": "ContentDate/Start desc",
        "$top":     max_results,
    }

    headers = {"Authorization": f"Bearer {token}"}
    resp    = requests.get(CDSE_SEARCH_URL, params=params, headers=headers)

    if resp.status_code != 200:
        raise RuntimeError(f"Search failed: {resp.status_code} — {resp.text[:300]}")

    products = resp.json().get("value", [])
    log.info(f"Found {len(products)} {collection} ({product_type}) products.")
    return products


def download_product(username: str, password: str,
                     product_id: str, product_name: str,
                     output_dir: str) -> str:
    """
    Download a single product from CDSE.
    CDSE download service requires a FRESH token obtained via requests.Session.
    The token used for search cannot be reused for download — must create new session.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(output_dir, f"{product_name}.zip")

    if Path(out_path).exists():
        log.info(f"Already downloaded, skipping: {product_name}")
        return out_path

    log.info(f"Downloading {product_name}...")

    # CDSE requires a new session with fresh token for downloads
    session = requests.Session()

    # Get fresh token into session
    token_resp = session.post(CDSE_TOKEN_URL, data={
        "client_id":  "cdse-public",
        "username":   username,
        "password":   password,
        "grant_type": "password",
    })
    token_resp.raise_for_status()
    access_token = token_resp.json()["access_token"]

    # Set auth header
    session.headers.update({"Authorization": f"Bearer {access_token}"})

    # Download
    url = f"{CDSE_DOWNLOAD_URL}('{product_id}')/$value"
    with session.get(url, stream=True, timeout=600, allow_redirects=True) as r:
        if r.status_code == 401:
            raise RuntimeError("Download auth failed — check credentials.")
        if r.status_code == 403:
            raise RuntimeError(
                "Access denied (403). You may need to accept CDSE Terms of Service.\n"
                "Login at https://dataspace.copernicus.eu/ and accept terms."
            )
        r.raise_for_status()

        total      = int(r.headers.get("content-length", 0))
        downloaded = 0

        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        mb  = downloaded / 1024 / 1024
                        print(f"\r  {pct:.1f}% ({mb:.0f} MB)", end="", flush=True)
    print()
    log.info(f"Saved → {out_path}")
    return out_path


def save_catalogue(products: list, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(products, f, indent=2, default=str)
    log.info(f"Catalogue saved → {path}")


def run_download_pipeline(config_path="config.yaml") -> None:
    cfg      = load_config(config_path)
    sc       = cfg["sentinel"]
    raw_dir  = cfg["paths"]["raw_data"]

    username = os.getenv("CDSE_USER") or os.getenv("SENTINEL_USER") or sc.get("user", "")
    password = os.getenv("CDSE_PASS") or os.getenv("SENTINEL_PASS") or sc.get("password", "")

    if not username or not password:
        raise ValueError(
            "CDSE credentials missing!\n"
            "Add to your .env file:\n"
            "  CDSE_USER=your@email.com\n"
            "  CDSE_PASS=yourpassword"
        )

    # Use one token for searching
    token = get_cdse_token(username, password)

    # ── Sentinel-1 SAR ────────────────────────────────────────────────────────
    s1_products = search_products(
        token, sc["aoi"], sc["start_date"], sc["end_date"],
        collection="SENTINEL-1", product_type="GRD", max_results=5,
    )
    save_catalogue(s1_products, f"{raw_dir}/s1_catalogue.json")

    for p in s1_products:
        try:
            download_product(username, password,
                             p["Id"], p["Name"],
                             f"{raw_dir}/sentinel1")
        except Exception as e:
            log.error(f"Failed to download {p['Name']}: {e}")
            continue

    # ── Sentinel-2 Optical ────────────────────────────────────────────────────
    s2_products = search_products(
        token, sc["aoi"], sc["start_date"], sc["end_date"],
        collection="SENTINEL-2", product_type="S2MSI2A",
        cloud_max=sc["cloud_cover_max"], max_results=5,
    )
    save_catalogue(s2_products, f"{raw_dir}/s2_catalogue.json")

    for p in s2_products:
        try:
            download_product(username, password,
                             p["Id"], p["Name"],
                             f"{raw_dir}/sentinel2")
        except Exception as e:
            log.error(f"Failed to download {p['Name']}: {e}")
            continue

    log.info("\nAll downloads complete.")


if __name__ == "__main__":
    run_download_pipeline()