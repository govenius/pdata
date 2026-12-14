
import unittest

import numpy as np

from pdata.analysis.heatmap import (heatmap, resample_onto_regular_grid,
                                    center_coordinates_to_edges, smallest_division, interp1d)

class TestHeatmap(unittest.TestCase):
  """ Tests for the pure-numeric helpers in analysis/heatmap.py. """

  def test_smallest_division(self):
    self.assertAlmostEqual(smallest_division(np.array([0, 1, 2, 3])), 1.0)
    self.assertAlmostEqual(smallest_division(np.array([3, 1, 0, 2])), 1.0)  # unsorted
    self.assertAlmostEqual(smallest_division(np.array([0, 0.5, 2.0])), 0.5) # smallest wins
    self.assertAlmostEqual(smallest_division(np.array([0, np.nan, 2.0])), 2.0) # NaN ignored
    self.assertEqual(smallest_division(np.array([5.0])), np.inf)  # <2 finite points
    self.assertEqual(smallest_division(np.array([2.0, 2.0, 2.0])), np.inf)  # all equal

  def test_center_coordinates_to_edges(self):
    edges = center_coordinates_to_edges(np.array([0.0, 1.0, 2.0]))
    self.assertEqual(list(edges), [-0.5, 0.5, 1.5, 2.5])
    # single value: dx defaults to 1
    edges = center_coordinates_to_edges(np.array([5.0]))
    self.assertEqual(list(edges), [4.5, 5.5])

  def test_interp1d(self):
    xp = np.array([0.0, 1.0, 2.0, 3.0])
    fp = np.array([10.0, 20.0, 30.0, 40.0])
    # nearest-neighbour within bounds
    out = interp1d(np.array([0.4, 1.6]), xp, fp)
    self.assertEqual(list(out), [10.0, 30.0])
    # out of bounds -> nan
    out = interp1d(np.array([5.0, -1.0, 1.0]), xp, fp)
    self.assertTrue(np.isnan(out[0]))
    self.assertTrue(np.isnan(out[1]))
    self.assertAlmostEqual(out[2], 20.0)
    # everything out of bounds -> all nan
    out = interp1d(np.array([10.0, 20.0]), xp, fp)
    self.assertTrue(np.all(np.isnan(out)))

  def test_resample_onto_regular_grid(self):
    x = np.linspace(0, 10, 11)
    t0 = np.array([x, x*2.0])
    t1 = np.array([x, x*2.0 + 1.0])
    common_x, img = resample_onto_regular_grid([t0, t1])
    self.assertEqual(img.shape, (2, len(common_x)))
    self.assertAlmostEqual(img[0, 0], 0.0)
    self.assertAlmostEqual(img[1, -1], 21.0)
    # dx_min forces a coarser grid
    _, img_coarse = resample_onto_regular_grid([t0, t1], dx_min=2.0)
    self.assertLess(img_coarse.shape[1], img.shape[1])

  def test_heatmap(self):
    x = np.linspace(0, 4, 5)
    traces = [ np.array([x, np.full(5, i*10.0)]) for i in (2, 0, 1) ]
    slowvals = [ 20.0, 0.0, 10.0 ]
    res = heatmap(traces, slowvals)
    self.assertEqual(set(res.keys()),
      {"img", "horizontal_axis", "vertical_axis",
       "horizontal_axis_edges", "vertical_axis_edges"})
    # traces are sorted by slow value
    self.assertEqual(list(res["vertical_axis"]), [0.0, 10.0, 20.0])
    self.assertAlmostEqual(res["img"][0, 0], 0.0)
    self.assertAlmostEqual(res["img"][1, 0], 10.0)
    self.assertAlmostEqual(res["img"][2, 0], 20.0)



  def test_resample_single_point_traces(self):
    # All traces have a single point: dx cannot be determined, falls
    # back to dx = 1.
    x, img = resample_onto_regular_grid([ np.array([[5.0], [10.0]]) ])
    self.assertEqual(list(x), [5.0])
    self.assertEqual(img.shape, (1, 1))
    self.assertAlmostEqual(img[0, 0], 10.0)

  def test_resample_mixed_single_point_trace(self):
    # A single-point trace alongside a regular one: dx comes from the
    # regular trace, and the single point lands on the nearest pixel.
    x, img = resample_onto_regular_grid([ np.array([[5.0], [10.0]]),
                                          np.array([[4.0, 6.0], [20.0, 30.0]]) ])
    self.assertEqual(list(x), [4.0, 6.0])
    self.assertEqual(img.shape, (2, 2))
    self.assertAlmostEqual(img[1, 0], 20.0)
    self.assertAlmostEqual(img[1, 1], 30.0)
    self.assertAlmostEqual(img[0, 0], 10.0)
    self.assertTrue(np.isnan(img[0, 1]))

  def test_resample_complex_x_with_zero_imaginary(self):
    # A complex dtype x coordinate with zero imaginary part is treated
    # as a real coordinate (can happen if y is complex).
    x, img = resample_onto_regular_grid([ np.array([[4.0+0j, 6.0+0j], [20.0, 30.0]]) ])
    self.assertEqual(list(x), [4.0, 6.0])
    self.assertTrue(np.all(np.isreal(x)))
    self.assertAlmostEqual(img[0, 0], 20.0)

  def test_heatmap_single_point_traces(self):
    res = heatmap([ np.array([[1.0], [10.0]]), np.array([[2.0], [20.0]]) ],
                  [0.0, 1.0])
    self.assertEqual(res["img"].shape, (2, 2))
    self.assertAlmostEqual(res["img"][0, 0], 10.0)
    self.assertAlmostEqual(res["img"][1, 1], 20.0)
    self.assertTrue(np.isnan(res["img"][0, 1]))
    self.assertTrue(np.isnan(res["img"][1, 0]))
