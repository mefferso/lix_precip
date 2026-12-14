"""Display-only layout for both station map generators."""

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy

from station_geography import county_boundaries, place_labels, references

DPI = 170
STROKE = 2.5


def fit(text, width):
    """Fit a single line to a pixel budget using its actual font metrics."""
    measured = text.get_window_extent().width
    if measured > width:
        text.set_fontsize(text.get_fontsize() * width / measured)


def create_map(bounds, office, title, region):
    x0, y0, x1, y1 = bounds
    height = 9.5
    width = height * (x1 - x0) / (y1 - y0)
    fw, fh = width + 2.85, height + (1.4 if region else 1.9)
    fig = plt.figure(figsize=(fw, fh), dpi=DPI)
    lines = [(office, 20), (title, 16)]
    if region:
        lines.append((region, 16))
    else:
        lines = [("National Weather Service", 28), (office, 26), (title, 18)]
    for i, (line, size) in enumerate(lines):
        text = fig.text(.5, 1 - (.06 + (i + .5) * (fh - height - .21) / 3) / fh,
                        line, ha="center", va="center", weight="bold", fontsize=size,
                        style="normal" if region else "italic")
        fit(text, (fw - .4) * DPI)
    ax = fig.add_axes([2.7 / fw, .15 / fh, width / fw, height / fh])
    ax.set_facecolor("#efefef")
    ax.spines[:].set_linewidth(1.8)
    return fig, ax


def draw_inset(fig, geo) -> None:
    ax_in = fig.add_axes([.15 / fig.get_figwidth(), 7.93 / fig.get_figheight(), 2.4 / fig.get_figwidth(), 1.72 / fig.get_figheight()])
    ax_in.set_facecolor("#ffffff")
    for s in ax_in.spines.values():
        s.set_linewidth(1.5)
        s.set_color("black")

    geo.states.plot(ax=ax_in, facecolor="#f0f0f0", edgecolor="#555555", linewidth=0.8, zorder=1)
    geo.lix.plot(ax=ax_in, facecolor="#ffb000", edgecolor="black", linewidth=1.2, zorder=2)

    lbls = gpd.GeoDataFrame(
        {"name": ["LA", "MS", "AL", "TX", "AR"]},
        geometry=gpd.points_from_xy([-92.2, -89.6, -86.8, -94.2, -92.5], [31.2, 32.8, 32.8, 31.5, 34.5]),
        crs=4326,
    ).to_crs(geo.index_domain.crs)

    for _, row in lbls.iterrows():
        ax_in.text(row.geometry.x, row.geometry.y, row["name"], ha="center", va="center", fontsize=9, fontweight="bold", color="#444444")

    minx, miny, maxx, maxy = geo.index_domain.total_bounds
    ax_in.set_xlim(minx, maxx)
    ax_in.set_ylim(miny, maxy)
    ax_in.set(xlabel="", ylabel="", xticks=[])
    ax_in.set_yticks([])


def legend(ax, config, regional):
    """Use the final map box, leaving room for the full-area locator."""
    fig = ax.figure
    frame = ax.get_position()
    left = .15 / fig.get_figwidth()
    height = frame.height if regional else frame.height - 1.84 / fig.get_figheight()
    panel = fig.add_axes([left, frame.y0, 2.4 / fig.get_figwidth(), height])
    panel.set(xticks=[], yticks=[])
    panel.spines[:].set_linewidth(1.5)
    label = config["label"].replace(" Temperature", "\nTemperature")
    fit(panel.text(.5, .97, label, ha="center", va="top", weight="bold",
                   fontsize=14), .93 * panel.bbox.width)
    panel.text(.5, .87, f"({config['units']})", ha="center", weight="bold", fontsize=12)
    levels = config["levels"]
    labels = [f"{a:g} – {b:g}" for a, b in zip(levels, levels[1:])]
    labels[-1] = f"≥ {levels[-2]:g}"
    step = .74 / (len(labels) + 1)
    for i, (name, color) in enumerate(zip(labels[::-1], config["colors"][::-1])):
        y = .82 - i * step
        panel.add_patch(Rectangle((.08, y - .35 * step), .24, .7 * step, color=color))
        fit(panel.text(.38, y, name, va="center", weight="bold", fontsize=12),
            .58 * panel.bbox.width)
    y = .82 - len(labels) * step
    panel.add_patch(Rectangle((.08, y - .35 * step), .24, .7 * step,
                              facecolor="#efefef", edgecolor="#aaa"))
    fit(panel.text(.38, y, f"< {levels[0]:g} or no data", va="center", weight="bold",
                   fontsize=11), .58 * panel.bbox.width)
    if regional or config["value_col"] != "precip_in":
        panel.text(.5, .045, "Red = QC excluded", ha="center", va="center",
                   weight="bold", color="#b01b1b", fontsize=11)
    return panel


def available(box, frame, occupied):
    return (frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
            and not any(box.overlaps(other) for other in occupied))


def cities_on_map(ax, cities, frame, pad):
    occupied = []
    markers = []
    for row in cities.itertuples():
        x, y = row.geometry.coords[0]
        marker, = ax.plot(x, y, "o", color="white", markeredgecolor="black",
                          markersize=4.5, zorder=7)
        occupied.append(marker.get_window_extent().padded(pad))
        markers.append((x, y, row.name))
    for x, y, name in markers:
        for dx, dy, ha, va in [(0, 8, "center", "bottom"), (0, -8, "center", "top"),
                               (8, 0, "left", "center"), (-8, 0, "right", "center")]:
            text = ax.annotate(name, (x, y), (dx, dy), textcoords="offset points",
                               fontsize=10, weight="bold", ha=ha, va=va, clip_on=True,
                               path_effects=[pe.withStroke(linewidth=STROKE, foreground="white")],
                               zorder=8)
            box = text.get_window_extent().padded(pad)
            if available(box, frame, occupied):
                occupied.append(box)
                break
            text.remove()
    return occupied


def priorities(rows, values):
    """Compare each valid report with up to eight nearby distinct sites."""
    xy = np.array([r.geometry.coords[0] for r in rows])
    good = np.array([not r.exclude_from_contours for r in rows])
    # Repeated feeds from one site should not dominate the baseline.
    sites = np.unique(xy[good], axis=0, return_index=True)[1]
    unique = np.flatnonzero(good)[sites]
    for i, point in enumerate(xy):
        distance = np.linalg.norm(xy - point, axis=1)
        nearby = unique[(distance[unique] > 100) & (distance[unique] <= 30000)]
        neighbors = nearby[np.argsort(distance[nearby], kind="stable")[:8]]
        contrast = 0.
        extreme = False
        if good[i] and len(neighbors):
            delta = values[i] - values[neighbors]
            extreme = len(delta) >= 3 and (delta.min() > 0 or delta.max() < 0)
            contrast = abs(np.median(delta)) + .5 * np.mean(abs(delta))
        yield (not good[i], -int(extreme), -contrast, len(nearby))


def annotate(ax, points, cities, config, gap=2, *, occupied=None):
    """Greedy maximal packing at output DPI. Keep station coordinates fixed."""
    unit = ax.figure.dpi / 72
    pad = (STROKE + gap) * unit / 2
    frame = ax.bbox.padded(-unit)
    if occupied is None:  # Full-area products keep their existing city reservations.
        occupied = cities_on_map(ax, cities, frame, pad)
    col = config["value_col"]
    rows = sorted((r for r in points.itertuples() if ax.viewLim.contains(*r.geometry.coords[0])),
                  key=lambda r: (r.geometry.x, r.geometry.y, r.stid, getattr(r, col),
                                 r.exclude_from_contours))
    values = np.array([getattr(r, col) for r in rows])
    ranks = list(priorities(rows, values)) if rows else []
    selected = []
    for i in sorted(range(len(rows)), key=ranks.__getitem__):
        row = rows[i]
        text = ax.text(row.geometry.x, row.geometry.y, config["value_fmt"].format(values[i]),
                       fontsize=11, weight="bold", ha="center", va="center", clip_on=True,
                       color="#ff2d2d" if row.exclude_from_contours else "white",
                       path_effects=[pe.withStroke(linewidth=STROKE, foreground="black")],
                       zorder=9)
        box = text.get_window_extent().padded(pad)
        # At the border use the nearest fitting alignment, keeping the
        # site under its label (within padding at the very edge).
        shift = np.maximum(frame.min - box.min + 1, 0) - np.maximum(box.max - frame.max + 1, 0)
        if shift.any():
            text.set_transform(offset_copy(ax.transData, x=shift[0], y=shift[1], units="dots"))
            box = text.get_window_extent().padded(pad)
        if available(box, frame, occupied):
            occupied.append(box)
            selected.append(i)
        else:
            text.remove()

    def metrics(indices):
        cells = {tuple(((ax.transData.transform(rows[i].geometry.coords[0]) - ax.bbox.min)
                        / ax.bbox.size * 6).astype(int)) for i in indices}
        return len(indices), len(cells), sum(ranks[i][1] == -1 for i in indices)
    print(config["label"], "stations, cells, extrema:", metrics(range(len(rows))), "->", metrics(selected))
    return [rows[i].stid for i in selected]


def finish_map(ax, geo, config, points, region_key):
    regional = region_key != "full"
    x0, y0, x1, y1 = geo.plot_domain.total_bounds
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[],
           xlabel="", ylabel="")
    ax.apply_aspect()
    if not regional:
        draw_inset(ax.figure, geo)
    legend(ax, config, regional)
    county_boundaries(ax, geo.counties)
    if regional:
        lines = references(ax, region_key)
        occupied = []
        annotate(ax, points, geo.cities, config, occupied=occupied)
        place_labels(ax, region_key, lines, occupied, available, geo.lix.boundary.union_all())
    else:
        annotate(ax, points, geo.cities, config)
