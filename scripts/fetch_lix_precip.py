#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import rasterio
import requests
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, bounds as window_bounds
from rasterio.windows import from_bounds
from shapely.geometry import box

# -----------------------------
# CONFIG
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SHAPE_DIR = DATA_DIR / "shapes"
OUT_DIR = ROOT / "docs"

RAW_DIR.mkdir(parents=True, exist_ok=True)
SHAPE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_TZ = ZoneInfo("America/Chicago")
FULL_AREA_KEY = "full"

# Full LIX plot extent
PLOT_BBOX = (-92.5, 28.5, -88.0, 32.0)

# Wider extent for the index (locator) map
INDEX_BBOX = (-95.0, 28.5, -84.0, 35.0)

DEFAULT_LOCATOR_INSET_BOUNDS = [0.00, 0.788, 0.24, 0.24]
LOCATOR_INSET_BOUNDS_BY_AREA = {
    "baton_rouge_metro": [0.00, 0.00, 0.24, 0.24],
    "new_orleans_metro": [0.76, -0.03, 0.24, 0.24],
    "coastal_ms": [0.76, 0.788, 0.24, 0.24],
    "plaquemines_parish": [0.76, 0.788, 0.24, 0.24],
}

CWA_URL = "https://www.weather.gov/source/gis/Shapefiles/WSOM/w_16ap26.zip"
COUNTY_URL = "https://www.weather.gov/source/gis/Shapefiles/County/c_16ap26.zip"
STATE_URL = "https://www.weather.gov/source/gis/Shapefiles/County/s_16ap26.zip"
TITLE_OFFICE = "National Weather Service New Orleans/Baton Rouge Louisiana"
SUBTITLE = "Estimated Rainfall"

DESCRIPTION = (
    "Liquid precipitation observed over the specified period.\n"
    "Rainfall shading is from official NWPS / RFC Stage IV multi-sensor QPE."
)

FULL_AREA_CITIES = [
    {"name": "Baton Rouge", "lat": 30.4515, "lon": -91.1871},
    {"name": "New Orleans", "lat": 29.9511, "lon": -90.0715},
    {"name": "Gulfport",    "lat": 30.3674, "lon": -89.0928},
    {"name": "McComb",      "lat": 31.2438, "lon": -90.4532},
    {"name": "Woodville",   "lat": 31.1046, "lon": -91.2993},
    {"name": "Hammond",     "lat": 30.5044, "lon": -90.4612},
    {"name": "Bogalusa",    "lat": 30.7910, "lon": -89.8487},
    {"name": "Houma",       "lat": 29.5958, "lon": -90.7195},
]

# Zoomed areas intentionally keep city samples sparse. Too many nearby towns make
# the labels fight each other and turn the map into meteorological spaghetti.
AREAS = {
    FULL_AREA_KEY: {
        "label": "Full LIX Area",
        "bbox": PLOT_BBOX,
        "cities": FULL_AREA_CITIES,
    },
    "baton_rouge_metro": {
        "label": "Baton Rouge Metro",
        "bbox": (-91.85, 30.00, -90.45, 31.05),
        "cities": [
            {"name": "Baton Rouge",     "lat": 30.4515, "lon": -91.1871},
            {"name": "Zachary",         "lat": 30.6485, "lon": -91.1565},
            {"name": "Denham Springs",  "lat": 30.4869, "lon": -90.9562},
            {"name": "Gonzales",        "lat": 30.2385, "lon": -90.9201},
            {"name": "Plaquemine",      "lat": 30.2891, "lon": -91.2343},
            {"name": "Donaldsonville",  "lat": 30.1010, "lon": -90.9929},
            {"name": "New Roads",       "lat": 30.7016, "lon": -91.4365},
            {"name": "St. Francisville", "lat": 30.7799, "lon": -91.3765},
            {"name": "Grosse Tete", "lat": 30.42, "lon": -91.43},
            {"name": "White Hall", "lat": 30.30, "lon": -90.70},
            {"name": "Montpelier", "lat": 30.68, "lon": -90.65},
            {"name": "Clinton", "lat": 30.86, "lon": -91.01},
            {"name": "Livonia", "lat": 30.57, "lon": -91.55},
            {"name": "Morganza", "lat": 30.74, "lon": -91.618},
            {"name": "Spillman", "lat": 30.93, "lon": -91.28},
            {"name": "Greensburg", "lat": 30.83, "lon": -90.67},
            {"name": "Felps", "lat": 30.98, "lon": -90.92},
            {"name": "Central", "lat": 30.55362, "lon": -91.03627},
            {"name": "Pride", "lat": 30.69, "lon": -90.98},
            {"name": "Livingston", "lat": 30.50, "lon": -90.74},
            {"name": "Albany", "lat": 30.51, "lon": -90.59},
            {"name": "White Castle", "lat": 30.16, "lon": -91.15},
            {"name": "Simmesport", "lat": 30.98, "lon": -91.82},
            {"name": "Batchelor", "lat": 30.84, "lon": -91.66},
            {"name": "Lettsworth", "lat": 30.93, "lon": -91.70},
        ],
    },
    "new_orleans_metro": {
        "label": "New Orleans Metro",
        "bbox": (-90.70, 29.50, -89.50, 30.25),
        "cities": [
            {"name": "French Quarter", "lat": 29.9511, "lon": -90.0715},
            {"name": "Kenner",      "lat": 29.9941, "lon": -90.2417},
            {"name": "LaPlace",     "lat": 30.0666, "lon": -90.4801},
            {"name": "Destrehan",   "lat": 29.9432, "lon": -90.3534},
            {"name": "Chalmette",   "lat": 29.9427, "lon": -89.9634},
            {"name": "Belle Chasse", "lat": 29.8549, "lon": -89.9906},
            {"name": "Violet",      "lat": 29.8958, "lon": -89.8978},
            {"name": "Avondale",      "lat": 29.90, "lon": -90.19},
            {"name": "Des Allemands",      "lat": 29.83, "lon": -90.43},
            {"name": "New Orleans East Area",      "lat": 30.07, "lon": -89.93},
            {"name": "Myrtle Grove",      "lat": 29.63, "lon": -89.95},
            {"name": "Lafitte",      "lat": 29.69, "lon": -90.10},
            {"name": "Larose",      "lat": 29.57, "lon": -90.37},
            {"name": "Yscloskey",      "lat": 29.84, "lon": -89.69},
            {"name": "Lockport",      "lat": 29.65517188, "lon": 90.53193954},
            {"name": "Raceland",      "lat": 29.72, "lon": -90.60},
            {"name": "Norco",      "lat": 30.00, "lon": -90.41},
        ],
    },
    "southwest_ms": {
        "label": "Southwest MS",
        "bbox": (-91.64, 30.73, -89.82, 31.92),
        "cities": [
            {"name": "Woodville",   "lat": 31.1046, "lon": -91.2993},
            {"name": "Liberty",     "lat": 31.1582, "lon": -90.8126},
            {"name": "McComb",      "lat": 31.2438, "lon": -90.4532},
            {"name": "Tylertown",   "lat": 31.1160, "lon": -90.1426},
            {"name": "Poplarville", "lat": 30.8402, "lon": -89.5342},
            {"name": "Osyka", "lat": 31.01, "lon": -90.47},
            {"name": "Crosby", "lat": 31.28, "lon": -91.06},
            {"name": "Centreville", "lat": 31.08, "lon": -91.07},
        ],
    },
    "coastal_la": {
        "label": "Coastal LA",
        "bbox": (-91.25, 29.05, -89.90, 30.00),
        "cities": [
            {"name": "Houma",   "lat": 29.58, "lon": -90.71},
            {"name": "Montegut",    "lat": 29.47, "lon": -90.57},
            {"name": "Cocodrie",    "lat": 29.24, "lon": -90.66},
            {"name": "Raceland",    "lat": 29.74, "lon": -90.57},
            {"name": "Thibodaux",    "lat": 29.79, "lon": -90.82},
            {"name": "Larose",    "lat": 29.57, "lon": -90.39},
            {"name": "Galliano",    "lat": 29.43, "lon": -90.31},
            {"name": "Leeville",    "lat": 29.24, "lon": -90.21},
            {"name": "Grand Isle",    "lat": 29.23, "lon": -90.01},            
        ],
    },
    "plaquemines_parish": {
        "label": "Plaquemines Parish",
        "bbox": (-90.22, 28.88, -88.95, 30.00),
        "cities": [
            {"name": "Belle Chasse", "lat": 29.8549, "lon": -89.9906},
            {"name": "Myrtle Grove", "lat": 29.63, "lon": -89.95},
            {"name": "Pointe a la Hache", "lat": 29.58, "lon": -89.8},
            {"name": "Port Sulphur", "lat": 29.48, "lon": -89.69},
            {"name": "Buras", "lat": 29.35, "lon": -89.53},
            {"name": "Venice", "lat": 29.28, "lon": -89.35},
        ],
    },
    "coastal_ms": {
        "label": "Coastal MS",
        "bbox": (-89.85, 29.95, -88.25, 30.91),
        "cities": [
            {"name": "Diamondhead",   "lat": 30.3946, "lon": -89.3639},
            {"name": "Pass Christian",    "lat": 30.32, "lon": -89.24},
            {"name": "Gulfport",      "lat": 30.3674, "lon": -89.0928},
            {"name": "Biloxi",        "lat": 30.3960, "lon": -88.8853},
            {"name": "Waveland", "lat": 30.29, "lon": -89.39},
            {"name": "Pascagoula",    "lat": 30.3658, "lon": -88.5561},
            {"name": "Saucier",    "lat": 30.63, "lon": -89.14},
            {"name": "Lyman",    "lat": 30.50, "lon": -89.13},
            {"name": "Vancleave",    "lat": 30.54, "lon": -88.67},
            {"name": "Wade",    "lat": 30.64, "lon": -88.57},
            {"name": "Pearlington",    "lat": 30.24, "lon": -89.60},
            {"name": "Picayune",    "lat": 30.53, "lon": -89.68},
        ],
    },
    "northshore": {
        "label": "Northshore of Lake Pontchartrain",
        "bbox": (-90.56, 30.15, -89.55, 31.00),
        "cities": [
            {"name": "Hammond",       "lat": 30.5044, "lon": -90.4612},
            {"name": "Madisonville",  "lat": 30.4030, "lon": -90.1617},
            {"name": "Covington",     "lat": 30.4755, "lon": -90.1009},
            {"name": "Mandeville",    "lat": 30.3583, "lon": -90.0656},
            {"name": "Slidell",       "lat": 30.2752, "lon": -89.7812},
            {"name": "Pearl River",   "lat": 30.3760, "lon": -89.7484},
            {"name": "Franklinton",   "lat": 30.8471, "lon": -90.1531},
            {"name": "Bogalusa",      "lat": 30.7910, "lon": -89.8487},
            {"name": "Amite", "lat": 30.73, "lon": -90.51}, 
            {"name": "Bush", "lat": 30.61, "lon": -89.90},
            {"name": "Folsom", "lat": 30.63, "lon": -90.20},
            {"name": "Ponchatoula", "lat": 30.43, "lon": -90.44},
        ],
    },
}

# Mapping keys to NOAA's exact filename strings and readable titles
PERIODS = {
    "24h": {"noaa_str": "1day", "days": 1, "title": "24-hr"},
    "2d":  {"noaa_str": "1day", "days": 2, "title": "2-Day"},
    "3d":  {"noaa_str": "1day", "days": 3, "title": "3-Day"},
    "4d":  {"noaa_str": "1day", "days": 4, "title": "4-Day"},
    "5d":  {"noaa_str": "1day", "days": 5, "title": "5-Day"},
    "6d":  {"noaa_str": "1day", "days": 6, "title": "6-Day"},
    "7d":  {"noaa_str": "1day", "days": 7, "title": "7-Day"},
    "10d": {"noaa_str": "1day", "days": 10, "title": "10-Day"},
    "14d": {"noaa_str": "1day", "days": 14, "title": "14-Day"},
    "30d": {"noaa_str": "1day", "days": 30, "title": "30-Day"},
    "mtd": {"noaa_str": "mtd", "days": 1, "title": "Month-to-Date"},
    "ytd": {"noaa_str": "ytd", "days": 1, "title": "Year-to-Date"},
}

# 16 Colors for the colormap.
COLORS = [
    "#67c6e5",  # 0.01 to 0.1 (Base example)
    "#6e9ad0",
    "#4b4aa7",
    "#57ea58",
    "#52b852",
    "#4d8c50",
    "#eceb59",
    "#efd27a",
    "#eda24f",
    "#ff4b4b",
    "#c7484d",
    "#a44a50",
    "#e43ee0",
    "#9362d6",
    "#d9d9d9",
    "#bcbcbc",  # Highest tier
]

CMAP = ListedColormap(COLORS)
CMAP.set_under((1, 1, 1, 0))   # <0.01 transparent
CMAP.set_bad("#8f8f8f")        # missing data gray


@dataclass
class TimeWindow:
    start: datetime
    end: datetime


def infer_default_end(now_utc: datetime | None = None) -> datetime:
    now_utc = now_utc or datetime.now(timezone.utc)
    today_12z = now_utc.replace(hour=12, minute=0, second=0, microsecond=0)

    # Start trying today's 12Z product at 13Z.
    # The workflow runs several times in the morning, so early failures can be
    # followed by later retries once water.noaa.gov posts the latest file.
    if now_utc >= today_12z + timedelta(hours=1):
        return today_12z
    return today_12z - timedelta(days=1)


def parse_end_arg() -> datetime:
    if len(sys.argv) > 1:
        return datetime.strptime(sys.argv[1], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    return infer_default_end()


def build_time_window(end_dt: datetime) -> TimeWindow:
    return TimeWindow(start=end_dt - timedelta(hours=24), end=end_dt)


def format_local_end(dt: datetime) -> str:
    local_dt = dt.astimezone(LOCAL_TZ)
    hour = local_dt.strftime("%I%p").lstrip("0").lower()
    return f"{hour} {local_dt.month}/{local_dt.day}/{local_dt.year}"


def precip_output_name(period_key: str, area_key: str) -> str:
    if area_key == FULL_AREA_KEY:
        return f"lix_{period_key}_precip_latest.png"
    return f"lix_{period_key}_precip_{area_key}_latest.png"


def download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    print(f"Downloading: {url}")
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def unzip(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)

    shp_files = list(out_dir.glob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(f"No .shp found in {zip_path}")
    return shp_files[0]


def load_shapes() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    cwa_zip = download_if_missing(CWA_URL, RAW_DIR / "w_16ap26.zip")
    county_zip = download_if_missing(COUNTY_URL, RAW_DIR / "c_16ap26.zip")
    state_zip = download_if_missing(STATE_URL, RAW_DIR / "s_16ap26.zip")

    cwa_shp = unzip(cwa_zip, SHAPE_DIR / "cwa")
    county_shp = unzip(county_zip, SHAPE_DIR / "county")
    state_shp = unzip(state_zip, SHAPE_DIR / "state")

    cwa = gpd.read_file(cwa_shp)
    counties = gpd.read_file(county_shp)
    states = gpd.read_file(state_shp)

    return cwa, counties, states


def stageiv_archive_url(end_dt: datetime, noaa_str: str) -> str:
    y = end_dt.strftime("%Y")
    m = end_dt.strftime("%m")
    d = end_dt.strftime("%d")
    ymd = end_dt.strftime("%Y%m%d")
    return f"https://water.noaa.gov/resources/downloads/precip/stageIV/{y}/{m}/{d}/nws_precip_{noaa_str}_{ymd}_conus.tif"


def fetch_stageiv_qpe(end_dt: datetime, noaa_str: str) -> Path:
    # Always pull from the archive structure, even for the current day,
    # to maintain consistent multi-day file naming conventions.
    tif_url = stageiv_archive_url(end_dt, noaa_str)
    tif_path = RAW_DIR / f"nws_precip_{noaa_str}_{end_dt.strftime('%Y%m%d')}_conus.tif"

    path = download_if_missing(tif_url, tif_path)
    print(f"Used source raster: {path}")
    return path


def prepare_geodata(
    cwa: gpd.GeoDataFrame,
    counties: gpd.GeoDataFrame,
    states: gpd.GeoDataFrame,
    plot_bbox: tuple[float, float, float, float],
    city_points: list[dict[str, float | str]],
):
    lix = cwa[cwa["CWA"] == "LIX"].copy()
    if lix.empty:
        raise RuntimeError("Could not find CWA=LIX in CWA shapefile.")

    counties = counties.to_crs(4326)
    states = states.to_crs(4326)
    lix = lix.to_crs(4326)

    plot_bounds = box(*plot_bbox)
    index_bounds = box(*INDEX_BBOX)

    counties = counties[counties.intersects(plot_bounds)].copy()
    states = states[states.intersects(index_bounds)].copy()
    counties["in_lix"] = counties["CWA"].astype(str).str[:3].eq("LIX")

    plot_domain = gpd.GeoDataFrame(geometry=[plot_bounds], crs=4326)

    cities_gdf = gpd.GeoDataFrame(
        city_points,
        geometry=gpd.points_from_xy([c["lon"] for c in city_points], [c["lat"] for c in city_points]),
        crs=4326,
    )
    cities_gdf = cities_gdf[cities_gdf.intersects(plot_bounds)].copy()

    target_crs = 3857
    return (
        lix.to_crs(target_crs),
        counties.to_crs(target_crs),
        states.to_crs(target_crs),
        plot_domain.to_crs(target_crs),
        cities_gdf.to_crs(target_crs),
    )


def read_raster_for_plotting(tif_path: Path, plot_bbox: tuple[float, float, float, float]):
    target_crs = "EPSG:3857"

    plot_box_4326 = gpd.GeoDataFrame(geometry=[box(*plot_bbox)], crs=4326)
    plot_box_3857 = plot_box_4326.to_crs(target_crs)
    xmin, ymin, xmax, ymax = plot_box_3857.total_bounds

    with rasterio.open(tif_path) as src:
        with WarpedVRT(src, crs=target_crs, resampling=Resampling.bilinear) as vrt:
            requested_window = from_bounds(xmin, ymin, xmax, ymax, transform=vrt.transform)
            requested_window = requested_window.round_offsets().round_lengths()

            full_window = Window(0, 0, vrt.width, vrt.height)
            window = requested_window.intersection(full_window)

            arr = vrt.read(1, window=window).astype(np.float32)

            nodata_value = vrt.nodata
            if nodata_value is not None and not np.isnan(nodata_value):
                arr = np.where(arr == nodata_value, np.nan, arr)

            arr = np.where(arr < 0, np.nan, arr)

            left, bottom, right, top = window_bounds(window, vrt.transform)

    extent_3857 = [left, right, bottom, top]
    return arr, extent_3857


def get_dynamic_levels(period_key: str, days: int) -> list[float]:
    """Returns logically scaled boundaries based on the timeframe (Must be 17 values to match 16 colors)"""
    if period_key == "ytd":
        # YTD: Capped at 120+ inches for South Louisiana's massive annual averages
        return [0.01, 0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 999]
    elif period_key == "mtd" or days >= 10:
        # Long-term (10 to 30 days): Heavy month
        return [0.01, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 60]
    elif days >= 4:
        # Mid-term (4 to 7 days): Tropical events
        return [0.01, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20, 25, 40]
    else:
        # Short-term (1 to 3 days): The user's expanded 24h scale
        return [0.01, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00, 8.00, 10.00, 15.00, 30.00]


def plot_map(
    window: TimeWindow,
    lix: gpd.GeoDataFrame,
    counties: gpd.GeoDataFrame,
    states: gpd.GeoDataFrame,
    plot_domain: gpd.GeoDataFrame,
    cities: gpd.GeoDataFrame,
    raster_arr: np.ndarray,
    raster_extent_3857: list[float],
    period_key: str,
    period_title: str,
    levels: list[float],
    norm: BoundaryNorm,
    area_key: str,
    area_label: str,
    area_bbox: tuple[float, float, float, float],
) -> None:
    minx, miny, maxx, maxy = plot_domain.total_bounds
    is_zoomed = area_key != FULL_AREA_KEY

    fig = plt.figure(figsize=(13, 11.5), facecolor="#f2f2f2")

    # Header block
    ax_head = fig.add_axes([0.025, 0.84, 0.95, 0.13])
    ax_head.set_facecolor("white")
    for s in ax_head.spines.values():
        s.set_linewidth(1.8)
        s.set_color("black")
    ax_head.set_xticks([])
    ax_head.set_yticks([])

    area_prefix = "" if not is_zoomed else f"{area_label} — "
    header_fontsize = 18 if not is_zoomed else 16

    ax_head.text(0.5, 0.78, SUBTITLE, ha="center", va="center", fontsize=24, fontweight="bold")
    ax_head.text(0.5, 0.60, "Data Source: water.noaa.gov", ha="center", va="center", fontsize=17, fontweight="bold")
    ax_head.text(0.5, 0.34, TITLE_OFFICE, ha="center", va="center", fontsize=17, fontweight="bold")
    ax_head.text(
        0.5,
        0.14,
        f"{area_prefix}{period_title} Precipitation Ending {format_local_end(window.end)}",
        ha="center",
        va="center",
        fontsize=header_fontsize,
        fontweight="bold",
    )

    # Main map. Keep the axes box fixed and allow the data to fill it so zoomed
    # maps do not collapse into a tiny strip with giant gray margins.
    ax = fig.add_axes([0.025, 0.07, 0.757, 0.77])
    ax.set_anchor("W")
    ax.set_aspect("auto")
    ax.set_facecolor("white")
    for s in ax.spines.values():
        s.set_linewidth(1.8)
        s.set_color("black")

    ax.imshow(
        raster_arr,
        extent=raster_extent_3857,
        origin="upper",
        cmap=CMAP,
        norm=norm,
        interpolation="bilinear",
        aspect="auto",
        zorder=0,
    )

    # Fade everything outside LIX, but keep raster visible underneath.
    plot_box_geom = plot_domain.geometry.iloc[0]
    lix_union = lix.geometry.union_all()
    outside_geom = plot_box_geom.difference(lix_union)
    outside_gdf = gpd.GeoDataFrame(geometry=[outside_geom], crs=plot_domain.crs)
    outside_gdf.plot(ax=ax, facecolor="white", edgecolor="none", alpha=0.40, zorder=1)

    counties.plot(ax=ax, facecolor="none", edgecolor="#b7b7b7", linewidth=0.55, zorder=2)
    states.plot(ax=ax, facecolor="none", edgecolor="#555555", linewidth=1.5, zorder=3)
    lix.boundary.plot(ax=ax, color="black", linewidth=2.5, zorder=4)

    # North Arrow
    north_arrow_x = 0.30 if area_key == "baton_rouge_metro" else 0.04
    ax.text(
        north_arrow_x, 0.14, 'N',
        ha='center', va='center', fontsize=26, fontweight='bold',
        transform=ax.transAxes, zorder=10,
        path_effects=[pe.withStroke(linewidth=4, foreground="white")]
    )
    ax.annotate(
        '', xy=(north_arrow_x, 0.11), xytext=(north_arrow_x, 0.03),
        arrowprops=dict(facecolor='black', edgecolor='white', width=8, headwidth=20, headlength=18),
        xycoords='axes fraction', textcoords='axes fraction', zorder=10
    )

    # Inset Map (Locator Map)
    locator_bounds = LOCATOR_INSET_BOUNDS_BY_AREA.get(area_key, DEFAULT_LOCATOR_INSET_BOUNDS)
    ax_in = ax.inset_axes(locator_bounds)
    ax_in.set_facecolor("#d4e6f1")
    for s in ax_in.spines.values():
        s.set_linewidth(1.5)
        s.set_color("black")

    states.plot(ax=ax_in, facecolor="#f0f0f0", edgecolor="#555555", linewidth=0.8, zorder=1)
    lix.plot(ax=ax_in, facecolor="#ff9900", edgecolor="black", linewidth=1.2, zorder=2)

    if is_zoomed:
        area_outline = gpd.GeoDataFrame(geometry=[box(*area_bbox)], crs=4326).to_crs(plot_domain.crs)
        area_outline.boundary.plot(ax=ax_in, color="#d00000", linewidth=1.8, zorder=4)

    lbls = gpd.GeoDataFrame(
        {"name": ["LA", "MS", "AL", "TX", "AR"]},
        geometry=gpd.points_from_xy([-92.2, -89.6, -86.8, -94.2, -92.5], [31.2, 32.8, 32.8, 31.5, 34.5]),
        crs=4326
    ).to_crs(plot_domain.crs)

    for _, row in lbls.iterrows():
        ax_in.text(
            row.geometry.x, row.geometry.y, row['name'],
            ha='center', va='center', fontsize=9, fontweight='bold', color='#444444', zorder=3
        )

    index_domain = gpd.GeoDataFrame(geometry=[box(*INDEX_BBOX)], crs=4326).to_crs(plot_domain.crs)
    inx_minx, inx_miny, inx_maxx, inx_maxy = index_domain.total_bounds

    ax_in.set_xlim(inx_minx, inx_maxx)
    ax_in.set_ylim(inx_miny, inx_maxy)
    ax_in.set_xticks([])
    ax_in.set_yticks([])

    # City dots, sampling, and labels
    rx_min, rx_max, ry_min, ry_max = raster_extent_3857
    height, width = raster_arr.shape
    label_offset = (maxy - miny) * (0.012 if is_zoomed else 0.015)
    city_fontsize = 9.5 if is_zoomed else 11
    marker_size = 4.5 if is_zoomed else 5

    for _, row in cities.iterrows():
        x, y = row.geometry.x, row.geometry.y
        val_str = "0.00"

        if rx_min <= x <= rx_max and ry_min <= y <= ry_max:
            col_idx = int((x - rx_min) / (rx_max - rx_min) * width)
            row_idx = int((ry_max - y) / (ry_max - ry_min) * height)

            col_idx = max(0, min(col_idx, width - 1))
            row_idx = max(0, min(row_idx, height - 1))

            val = raster_arr[row_idx, col_idx]

            if np.isfinite(val) and val > 0:
                val_str = f"{val:.2f}"

        label_text = f"{row['name']}\n{val_str}\""

        ax.plot(x, y, 'o', color='white', markeredgecolor='black', markersize=marker_size, zorder=5)
        ax.text(
            x, y + label_offset, label_text,
            color='black', fontsize=city_fontsize, fontweight='bold', ha='center', va='bottom',
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
            zorder=6
        )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])

    # Legend panel
    ax_leg = fig.add_axes([0.782, 0.07, 0.193, 0.77])
    ax_leg.set_facecolor("white")
    for s in ax_leg.spines.values():
        s.set_linewidth(1.8)
        s.set_color("black")
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])

    ax_leg.text(0.5, 0.96, "Rainfall\n(Inches)", ha="center", va="top", fontsize=16, fontweight="bold")

    labels = []
    for i in range(len(levels) - 1):
        if i == len(levels) - 2:
            labels.append(f"Greater than {levels[i]:g}")
        else:
            labels.append(f"{levels[i]:g} to {levels[i+1]:g}")

    labels = labels[::-1]

    y0 = 0.86
    dy = 0.041
    for i, (label, color) in enumerate(zip(labels, COLORS[::-1])):
        y = y0 - i * dy
        ax_leg.add_patch(
            plt.Rectangle((0.10, y - 0.016), 0.20, 0.026, color=color, transform=ax_leg.transAxes, clip_on=False)
        )
        ax_leg.text(0.36, y - 0.003, label, fontsize=10, va="center", ha="left")

    y = y0 - len(labels) * dy
    ax_leg.add_patch(
        plt.Rectangle((0.10, y - 0.016), 0.20, 0.026, color="#8f8f8f", transform=ax_leg.transAxes, clip_on=False)
    )
    ax_leg.text(0.36, y - 0.003, "Missing data", fontsize=10, va="center", ha="left")

    png_path = OUT_DIR / precip_output_name(period_key, area_key)
    fig.savefig(
        png_path,
        dpi=170,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def write_outputs(window: TimeWindow, generated_maps: dict[str, dict[str, object]]) -> None:
    json_path = OUT_DIR / "latest.json"

    data = {
        "start_utc": window.start.isoformat(),
        "end_utc": window.end.isoformat(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "maps": generated_maps
    }

    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    end_dt = parse_end_arg()
    window = build_time_window(end_dt)

    cwa, counties, states = load_shapes()

    generated_maps = {}

    for period_key, period_info in PERIODS.items():
        print(f"--- Processing {period_info['title']} ---")
        try:
            days = period_info.get("days", 1)
            noaa_str = period_info["noaa_str"]

            levels = get_dynamic_levels(period_key, days)
            norm = BoundaryNorm(levels, CMAP.N, clip=False)

            source_tif_name = None
            generated_maps[period_key] = {
                "image": precip_output_name(period_key, FULL_AREA_KEY),
                "source_tif": None,
                "areas": {},
            }

            for area_key, area_info in AREAS.items():
                print(f"  Area: {area_info['label']}")
                area_bbox = area_info["bbox"]
                area_cities = area_info["cities"]

                lix, counties_p, states_p, plot_domain, cities_p = prepare_geodata(
                    cwa, counties, states, area_bbox, area_cities
                )

                if days == 1:
                    tif_path = fetch_stageiv_qpe(window.end, noaa_str)
                    raster_arr, raster_extent_3857 = read_raster_for_plotting(tif_path, area_bbox)
                    source_tif_name = tif_path.name
                else:
                    sum_arr = None
                    raster_extent_3857 = None

                    for i in range(days):
                        day_dt = window.end - timedelta(days=i)
                        tif_path = fetch_stageiv_qpe(day_dt, noaa_str)
                        arr, ext = read_raster_for_plotting(tif_path, area_bbox)

                        if sum_arr is None:
                            sum_arr = arr
                            raster_extent_3857 = ext
                        else:
                            all_nan = np.isnan(sum_arr) & np.isnan(arr)
                            sum_arr = np.nansum([sum_arr, arr], axis=0)
                            sum_arr[all_nan] = np.nan

                    raster_arr = sum_arr
                    source_tif_name = f"Calculated_{days}day_sum"

                plot_map(
                    window,
                    lix,
                    counties_p,
                    states_p,
                    plot_domain,
                    cities_p,
                    raster_arr,
                    raster_extent_3857,
                    period_key,
                    period_info["title"],
                    levels,
                    norm,
                    area_key,
                    area_info["label"],
                    area_bbox,
                )

                image_name = precip_output_name(period_key, area_key)
                generated_maps[period_key]["areas"][area_key] = {
                    "label": area_info["label"],
                    "image": image_name,
                }
                print(f"  Saved map to {OUT_DIR / image_name}")

            generated_maps[period_key]["source_tif"] = source_tif_name

        except Exception as e:
            print(f"Skipping {period_key}: {e}")

    write_outputs(window, generated_maps)
    print("Finished generating all maps.")


if __name__ == "__main__":
    main()
