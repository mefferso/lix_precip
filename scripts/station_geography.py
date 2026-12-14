"""Regional station references. Coordinates are longitude, latitude (WGS84)."""
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
from matplotlib import rc_context
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
from pyproj import Transformer
from shapely import get_parts, line_merge
from shapely.geometry import box
from shapely.prepared import prep

ASSETS = Path(__file__).resolve().parents[1] / "data/station_reference"
FONT = ASSETS / "SourceSans3-Semibold.ttf"
IVORY = "#FFFBEB"
INK = "#111827"
PROJECT = Transformer.from_crs(4326, 3857, always_xy=True)

# NWPS town centers and Census TIGER/Line places. Hammond's center is west
# of the crop, so use a representative point of its visible municipal area.
REGIONAL = {
    "baton_rouge_metro": ([
        ("Baton Rouge", -91.1871, 30.4515), ("Zachary", -91.1565, 30.6485),
        ("Denham Springs", -90.9562, 30.4869), ("Gonzales", -90.9201, 30.2385),
        ("Plaquemine", -91.2438, 30.2832),
    ], ["I-10", "I-12", "I-110"]),
    "southwest_ms": ([
        ("McComb", -90.4532, 31.2438), ("Liberty", -90.7983, 31.1619),
        ("Tylertown", -90.1449, 31.1172), ("Brookhaven", -90.4432, 31.5791),
    ], ["I-55", "US-98"]),
    "coastal_la": ([
        ("Houma", -90.7195, 29.5958), ("Thibodaux", -90.8146, 29.7949),
        ("Raceland", -90.6298, 29.7235), ("Larose", -90.3762, 29.5652),
        ("Galliano", -90.3077, 29.4459),
    ], ["US-90", "LA-1"]),
    "coastal_ms": ([
        ("Bay St. Louis", -89.3588, 30.3234), ("Gulfport", -89.0928, 30.3674),
        ("Biloxi", -88.8853, 30.3960), ("Pascagoula", -88.5561, 30.3658),
    ], ["I-10", "US-49", "US-90"]),
    "plaquemines_parish": ([
        ("Belle Chasse", -90.0033, 29.8587), ("Port Sulphur", -89.7220, 29.5045),
        ("Buras", -89.5240, 29.3537), ("Venice", -89.3644, 29.2876),
        ("Pointe à la Hache", -89.7808, 29.5738),
    ], ["LA-23", "LA-39"]),
    "new_orleans_metro": ([
        ("New Orleans", -90.0715, 29.9511), ("Kenner", -90.2548, 30.0102),
        ("Chalmette", -89.9660, 29.9440), ("Belle Chasse", -90.0033, 29.8587),
    ], ["I-10", "I-610", "I-310", "US-90"]),
    "northshore": ([
        ("Hammond", -90.41930, 30.51811), ("Covington", -90.1009, 30.4755),
        ("Mandeville", -90.0656, 30.3583), ("Slidell", -89.7812, 30.2752),
    ], ["I-12", "I-59", "I-10"]),
}


@lru_cache(maxsize=1)
def roads():
    return gpd.read_file(ASSETS / "roads.geojson").to_crs(3857)


def _stroke(ax, segments, color, width, casing, z, dashed=False):
    """Lengths in pixels at a 900 px map width, independent of export DPI."""
    if not segments:
        return
    pt = ax.bbox.width / 900 * 72 / ax.figure.dpi
    pattern = (0, (6 * pt, 4 * pt)) if dashed else "solid"
    # Matplotlib normally multiplies dash lengths by linewidth. Keep both
    # passes in phase and draw all casings before any foreground segments.
    with rc_context({"lines.scale_dashes": False}):
        for ink, weight in [(IVORY, casing), (color, width)]:
            layer = LineCollection(segments, colors=ink, linewidths=weight * pt,
                                   linestyles=pattern, capstyle="butt", zorder=z)
            ax.add_collection(layer, autolim=False)


def county_boundaries(ax, counties):
    # Merge coincident sides before dashing so neighbors cannot fill the gaps.
    edges = counties.boundary.intersection(box(*ax.viewLim.extents))
    merged = line_merge(edges.union_all())
    _stroke(ax, [g.coords for g in get_parts(merged) if not g.is_empty],
            "#475569", 1, 1.8, 3, dashed=True)


def references(ax, region):
    """Return visible route segments for sparse highway labels."""
    _, routes = REGIONAL[region]
    network = roads()
    lines = network[network.route.isin(routes)].clip(
        box(*ax.viewLim.extents)).explode(index_parts=False)
    interstate = lines.route.str.startswith("I-")
    _stroke(ax, [g.coords for g in lines[~interstate].geometry], "#52525B", 1.4, 2.6, 2.3)
    _stroke(ax, [g.coords for g in lines[interstate].geometry], "#292D3A", 2.1, 3.6, 2.4)
    return lines


def place_labels(ax, region, lines, occupied, available, outline):
    """Work in 900-wide panel pixels. Never displace a station to fit a reference."""
    coastline = prep(outline)
    towns, routes = REGIONAL[region]
    scale = ax.bbox.width / 900
    pt = scale * 72 / ax.figure.dpi
    frame = ax.bbox.padded(-2 * scale)
    halo = [pe.withStroke(linewidth=2 * pt, foreground=IVORY)]

    # Matplotlib centers a stroke on the glyph edge. Four pixels leave two outside.
    text_halo = [pe.withStroke(linewidth=4 * pt, foreground=IVORY)]

    def label(name, xy, size, dx=0, dy=0, *, route_label=False):
        text = ax.annotate(name, xy, xytext=(dx * pt, dy * pt), textcoords="offset points",
                           ha="left" if dx > 0 else "right" if dx < 0 else "center",
                           va="bottom" if dy > 0 else "top" if dy < 0 else "center",
                           fontproperties=FontProperties(fname=FONT, size=size * pt),
                           color=INK, path_effects=text_halo,
                           clip_on=True, zorder=3.5 if route_label else 4.8)
        bounds = text.get_window_extent().padded(2.5 * scale)
        area = bounds.transformed(ax.transData.inverted())
        if available(bounds, frame, occupied) and not coastline.intersects(box(*area.extents)):
            occupied.append(bounds)
            return True
        text.remove()
        return False

    for name, lon, lat in towns:
        xy = PROJECT.transform(lon, lat)
        if not ax.viewLim.contains(*xy):
            continue
        marker, = ax.plot(*xy, "o", markersize=5 * pt, markerfacecolor="none",
                          markeredgecolor=INK, markeredgewidth=1.2 * pt,
                          path_effects=halo, zorder=4.7)
        bounds = marker.get_window_extent().padded(2 * scale)
        visible = (available(bounds, frame, occupied) and not coastline.intersects(
            box(*bounds.transformed(ax.transData.inverted()).extents)))
        if visible:
            occupied.append(bounds)
        else:
            marker.remove()
        offsets = [(0, 7), (0, -7), (7, 0), (-7, 0),
                   (6, 6), (-6, 6), (6, -6), (-6, -6),
                   (0, 15), (0, -15), (15, 0), (-15, 0),
                   (10, 12), (-10, 12), (10, -12), (-10, -12),
                   (0, 21), (0, -21), (-10, -18), (10, -18), (-10, 18), (10, 18),
                   (-14, -22), (14, -22), (-14, 22), (14, 22)]
        if not visible:
            offsets += [(0, -27), (0, 27), (-22, 0), (22, 0), (-20, -13), (20, 13)]
        placed = any(label(name, xy, size, *offset)
                     for size in (14, 12) for offset in offsets)
        if not placed and visible:
            marker.remove()
            occupied.pop()

    for route in routes:
        segments = lines[lines.route == route].geometry
        for line in sorted(segments, key=lambda g: -g.length):
            if line.length / ax.viewLim.width * 900 < 42:
                continue
            if any(label(route, line.interpolate(t, normalized=True).coords[0], 12.5, route_label=True)
                   for t in (.5, .33, .67, .2, .8)):
                break
