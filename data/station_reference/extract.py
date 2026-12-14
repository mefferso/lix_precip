"""Offline rebuild: python extract.py DIRECTORY containing the four TIGER ZIPs.

US Census Bureau, public domain, https://www2.census.gov/geo/tiger/TIGER2025/
Use PRISECROADS/tl_2025_{22,28}_prisecroads.zip and PLACE/tl_2025_{22,28}_place.zip.
Only the output GeoJSON is used during map generation.
"""
from pathlib import Path
import sys

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


def read(kind):
    return pd.concat([gpd.read_file(Path(sys.argv[1]) / f"tl_2025_{state}_{kind}.zip")
                      for state in ("22", "28")], ignore_index=True).to_crs(4326)


if __name__ == "__main__":
    names = {f"I- {n}": f"I-{n}" for n in (10, 12, 55, 59, 110, 310, 610)}
    names.update({f"US Hwy {n}": f"US-{n}" for n in (49, 90, 98)})
    names.update({f"State Rte {n}": f"LA-{n}" for n in (1, 23, 39)})
    roads = read("prisecroads")
    roads["route"] = roads.FULLNAME.map(names)
    roads = roads.dropna(subset=["route"])[["route", "geometry"]]
    roads = roads.clip(box(-91.56, 28.87, -88.24, 31.86)).to_crs(3857)
    roads.geometry = roads.simplify(24)
    roads.to_crs(4326).to_file(Path(__file__).with_name("roads.geojson"),
                               driver="GeoJSON", COORDINATE_PRECISION=5)
    places = read("place")
    print(places[places.NAME == "Hammond"].intersection(
        box(-90.45, 30.15, -89.45, 30.75)).representative_point())
