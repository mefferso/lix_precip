"""Offline regression tests for the regional station layers."""
import unittest
from itertools import combinations
from types import SimpleNamespace

import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point, box

import build_lix_obs_archive_maps as archive
import build_lix_obs_maps as current
from station_geography import PROJECT, REGIONAL, roads
from station_layout import create_map, finish_map


class RegionalTests(unittest.TestCase):
    def test_region_coverage(self):
        self.assertEqual(current.REGIONS, archive.REGIONS)
        self.assertEqual(set(REGIONAL), set(current.REGIONS) - {"full"})
        self.assertIs(current.finish_map, archive.finish_map)
        for key, (towns, routes) in REGIONAL.items():
            domain = box(*current.REGIONS[key]["bbox"])
            for name, lon, lat in towns:
                self.assertTrue(domain.contains(Point(lon, lat)), name)
            bounds = PROJECT.transform_bounds(*domain.bounds)
            subset = roads().clip(box(*bounds))
            self.assertTrue(set(routes).issubset(subset.route), key)
        self.assertEqual({name for name, *_ in REGIONAL["northshore"][0]},
                         {"Covington", "Hammond", "Mandeville", "Slidell"})

    def test_station_priority_and_bounds(self):
        region = current.REGIONS["northshore"]
        bounds = PROJECT.transform_bounds(*region["bbox"])
        domain = gpd.GeoDataFrame(geometry=[box(*bounds)], crs=3857)
        geo = SimpleNamespace(plot_domain=domain, counties=domain, lix=domain, cities=None)
        # A QC-excluded station directly at each town must survive.
        sites = [Point(*PROJECT.transform(x, y)) for _, x, y in REGIONAL["northshore"][0]]
        points = gpd.GeoDataFrame(dict(stid=list("ABCD"), precip_in=[.5, 1, 2, 3],
                                       exclude_from_contours=True), geometry=sites, crs=3857)
        fig, ax = create_map(bounds, "Office", "Rain", region["label"])
        self.addCleanup(plt.close, fig)
        finish_map(ax, geo, current.DATASETS["precip_24h"], points, "northshore")
        fig.canvas.draw()
        stations = [t for t in ax.texts if t.get_zorder() == 9]
        self.assertEqual(len(stations), 4)
        self.assertTrue(all(t.get_color() == "#ff2d2d" for t in stations))
        self.assertEqual(len(ax.lines), 0)
        names = [t.get_text() for t in ax.texts]
        self.assertEqual(names.count("I-12"), 1)
        self.assertIn("Hammond", names)
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("", ""))
        self.assertAlmostEqual(ax.bbox.height, fig.axes[-1].bbox.height)
        boxes = [t.get_window_extent().padded(3 if t in stations else 2 * ax.bbox.width / 900)
                 for t in ax.texts]
        for b in boxes:
            self.assertTrue(ax.bbox.contains(*b.min) and ax.bbox.contains(*b.max))
        for a, b in combinations(boxes, 2):
            self.assertFalse(a.overlaps(b))

    def test_line_dimensions_at_display_width(self):
        from matplotlib.colors import to_hex
        from station_geography import county_boundaries, references

        bounds = PROJECT.transform_bounds(*current.REGIONS["new_orleans_metro"]["bbox"])
        fig, ax = create_map(bounds, "Office", "Rain", "Metro")
        self.addCleanup(plt.close, fig)
        ax.set(xlim=bounds[::2], ylim=bounds[1::2], aspect="equal")
        ax.apply_aspect()
        references(ax, "new_orleans_metro")
        x0, y0, x1, y1 = bounds
        mid = (x0 + x1) / 2
        counties = gpd.GeoDataFrame(geometry=[box(x0, y0, mid, y1), box(mid, y0, x1, y1)],
                                    crs=3857)
        county_boundaries(ax, counties)
        px = fig.dpi / 72 * 900 / ax.bbox.width
        expected = [("#fffbeb", 2.6), ("#52525b", 1.4), ("#fffbeb", 3.6),
                    ("#292d3a", 2.1), ("#fffbeb", 1.8), ("#475569", 1)]
        self.assertEqual(len(ax.collections), len(expected))
        for layer, (color, width) in zip(ax.collections, expected):
            self.assertEqual(to_hex(layer.get_colors()[0]), color)
            self.assertAlmostEqual(layer.get_linewidths()[0] * px, width)
            pattern = layer.get_linestyles()[0][1]
            if layer.get_zorder() == 3:
                self.assertAlmostEqual(pattern[0] * px, 6)
                self.assertAlmostEqual(pattern[1] * px, 4)
            else:
                self.assertIsNone(pattern)
