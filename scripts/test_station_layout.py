"""Run with python -m unittest discover -s scripts."""
import unittest
from itertools import combinations

import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point

from station_layout import STROKE, annotate, create_map, legend

RAIN = dict(value_col="rain", value_fmt="{:.2f}", levels=[.01, .1, 1, 2],
            colors=["blue", "green", "yellow"], label="24 Hour Rainfall", units="Inches")


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.fig, self.ax = create_map((0, 0, 10000, 10000), "Office", "Date range " * 15,
                                       "Northshore of Lake Pontchartrain")
        self.ax.set(xlim=(0, 10000), ylim=(0, 10000), aspect="equal")
        self.ax.apply_aspect()
        self.cities = gpd.GeoDataFrame({"name": ["City"]}, geometry=[Point(5000, 5000)])
        self.addCleanup(plt.close, self.fig)

    def render(self, records):
        points = gpd.GeoDataFrame(records, columns=["stid", "geometry", "rain", "exclude_from_contours"],
                                  geometry="geometry")
        original = points.copy()
        selected = annotate(self.ax, points, self.cities, RAIN)
        self.assertTrue(original.equals(points))
        self.fig.canvas.draw()
        boxes = [t.get_window_extent().padded(STROKE * self.fig.dpi / 144)
                 for t in self.ax.texts + list(self.ax.lines)]
        for box in boxes:
            self.assertTrue(self.ax.bbox.contains(*box.min))
            self.assertTrue(self.ax.bbox.contains(*box.max))
        for a, b in combinations(boxes, 2):
            self.assertFalse(a.overlaps(b))
        return selected

    def test_extent_marker_city_and_edges(self):
        ids = self.render([("outside", Point(-1, 10), 99, False),
                           ("edge", Point(1, 1), 10, False),
                           ("marker", Point(5000, 5000), 1, False),
                           ("city", Point(5000, 5230), 2, False),
                           ("isolated", Point(9000, 9000), 1, True)])
        self.assertCountEqual(ids, ["edge", "isolated"])
        self.assertEqual(self.ax.texts[-1].get_color(), "#ff2d2d")

    def test_permutation_and_qc(self):
        rows = [(str(i), Point(1000 + i * 83, 2000 + i * 13), i % 7, False) for i in range(50)]
        rows.append(("excluded", rows[0][1], 90, True))
        ids = self.render(rows)
        self.assertNotIn("excluded", ids)
        self.assertGreater(len(ids), 1)
        for artist in list(self.ax.texts) + list(self.ax.lines):
            artist.remove()
        self.assertEqual(ids, self.render(rows[::-1]))

    def test_high_and_low(self):
        rows = [("high", Point(1000, 1000), 9, False), ("low", Point(9000, 9000), 0, False)]
        rows.extend((str(i), Point(x, x), 4, False) for i, x in enumerate([1020, 3000, 7000, 8990]))
        self.assertCountEqual(self.render(rows), ["high", "low", "1", "2"])

    def test_panel_and_title(self):
        panel = legend(self.ax, RAIN, True)
        self.fig.canvas.draw()
        self.assertAlmostEqual(panel.bbox.y0, self.ax.bbox.y0)
        self.assertAlmostEqual(panel.bbox.y1, self.ax.bbox.y1)
        self.assertLess(panel.bbox.x1, self.ax.bbox.x0)
        for parent in [panel, self.fig]:
            for text in parent.texts:
                box = text.get_window_extent()
                self.assertTrue(parent.bbox.contains(*box.min))
                self.assertTrue(parent.bbox.contains(*box.max))
