"""
One-time Earth Engine setup check for src/data/gee_ingest.py.

Run this from the flood_system/ directory:
    python check_gee_auth.py

It tells you exactly what's missing rather than guessing. Earth Engine
access needs THREE things, and this script checks them in order:

  1. The `earthengine-api` package installed (already in requirements.txt).
  2. A Google Cloud project with the Earth Engine API enabled, associated
     with your Google account. Free/noncommercial use is fine (Community
     tier), but Earth Engine's current auth model still requires a project
     to be registered — see:
     https://developers.google.com/earth-engine/guides/auth
  3. A one-time interactive login on THIS machine, which opens a browser
     under your Google account — this cannot be done for you by an
     automated script or from a remote session, only run locally by you.

Usage once everything is set up: put your project ID in config.yaml under
`gee.project`, then run/import src/data/gee_ingest.py normally.
"""

import sys


def main():
    try:
        import ee
    except ImportError:
        print("[FAIL] earthengine-api is not installed.")
        print("       Run: pip install earthengine-api")
        sys.exit(1)
    print("[OK]   earthengine-api is installed.")

    try:
        import yaml
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f)
        project = ((cfg.get("gee") or {}).get("project") or "").strip()
    except FileNotFoundError:
        print("[WARN] config.yaml not found in the current directory — run this "
              "from flood_system/. Proceeding with no project id.")
        project = ""

    if not project:
        print("[WARN] config.yaml -> gee.project is empty.")
        print("       You need a Google Cloud project with the Earth Engine API enabled.")
        print("       If you don't have one yet:")
        print("         1. Go to https://console.cloud.google.com/projectcreate")
        print("         2. Create a project (any name), note its Project ID")
        print("         3. Enable the Earth Engine API for it:")
        print("            https://console.cloud.google.com/apis/library/earthengine.googleapis.com")
        print("         4. Register it for Earth Engine (free/noncommercial is fine):")
        print("            https://code.earthengine.google.com/register")
        print("       Then put the Project ID in config.yaml under gee.project.")
    else:
        print(f"[OK]   config.yaml -> gee.project = '{project}'")

    print("\nAttempting ee.Initialize() ...")
    try:
        ee.Initialize(project=project or None)
        # A cheap real call — proves auth + project both actually work,
        # not just that Initialize() didn't immediately throw.
        info = ee.Number(1).add(1).getInfo()
        print(f"[OK]   Earth Engine is ready (test call returned {info}).")
        print("       gee_ingest.py should work now.")
        return
    except Exception as e:
        print(f"[FAIL] ee.Initialize() failed: {e}")

    print("\nTrying ee.Authenticate() — this will open a browser window for you")
    print("to sign in with the Google account tied to your Cloud project.")
    try:
        ee.Authenticate()
        ee.Initialize(project=project or None)
        info = ee.Number(1).add(1).getInfo()
        print(f"[OK]   Authenticated and initialised (test call returned {info}).")
        print("       gee_ingest.py should work now.")
    except Exception as e:
        print(f"[FAIL] Still not working: {e}")
        print("       Double-check: project ID is correct, Earth Engine API is enabled")
        print("       for that project, and the project is registered at")
        print("       https://code.earthengine.google.com/register")
        sys.exit(1)


if __name__ == "__main__":
    main()
