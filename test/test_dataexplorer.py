
import os
import shutil
import tempfile
import time

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.collections

from pdata.analysis import dataexplorer


class TestDataSelector(unittest.TestCase):
  """ Tests for dataexplorer.data_selector().

     The data dirs created here only need to pass
     dataexplorer.is_valid_pdata_dir(), since data_selector() doesn't
     read the data itself. Modification times are set explicitly to
     keep the tests independent of real-world timing.
  """

  @classmethod
  def setUpClass(cls):
    cls._data_root = tempfile.mkdtemp(prefix='pdata_test_dataexplorer_')

    # A fixed base time so mtimes are deterministic
    t0 = time.time() - 3600

    def make_datadir(dirname, mtime, tabular_data=b"# col (unit)\tcol2 ()\n1\t2\n"):
      d = os.path.join(cls._data_root, dirname)
      os.makedirs(d)
      with open(os.path.join(d, 'tabular_data.dat'), 'wb') as f:
        f.write(tabular_data)
      os.utime(os.path.join(d, 'tabular_data.dat'), (mtime, mtime))
      return d

    cls._typical_datadir = make_datadir(
      '2026-01-01_00-00-00_000_power-sweep', t0)
    cls._timestamp_after_typical = t0 + 5
    cls._single_row_datadir = make_datadir(
      '2026-01-01_01-00-00_000_power-sweep', t0 + 10)
    cls._no_rows_datadir = make_datadir(
      '2026-01-01_02-00-00_000_power-sweep', t0 + 20)
    # A legacy-named .dat file (renamed) --> not a valid pdata data dir
    cls._legacy_datadir = make_datadir(
      '2026-01-01_03-00-00_000_power-sweep', t0 + 30)
    os.rename(os.path.join(cls._legacy_datadir, 'tabular_data.dat'),
              os.path.join(cls._legacy_datadir, 'differently_named_data.dat'))
    # Newest valid data dir
    cls._single_column_datadir = make_datadir(
      '2026-01-01_04-00-00_000_single-col', t0 + 40)
    # Empty tabular_data.dat --> not a valid pdata data dir
    cls._empty_datadir = make_datadir(
      '2026-01-01_05-00-00_000_power-sweep', t0 + 50, tabular_data=b"")

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls._data_root)

  def test_dataexplorer_selector(self):
    # Test the graphical dataset selector
    sel = dataexplorer.data_selector(self._data_root)
    self.assertEqual(len(sel.options), 4)
    self.assertTrue(os.path.split(self._single_column_datadir)[-1] in sel.options)
    self.assertTrue(os.path.split(self._no_rows_datadir)[-1] in sel.options)
    self.assertTrue(os.path.split(self._single_row_datadir)[-1] in sel.options)
    self.assertTrue(os.path.split(self._typical_datadir)[-1] in sel.options)
    self.assertTrue(sel.options[3].endswith("power-sweep"))
    self.assertEqual(len(sel.value), 1)
    self.assertTrue(sel.value[0].endswith("single-col"))

    # Test age_filter
    sel = dataexplorer.data_selector(self._data_root,
                                     age_filter=time.time() - self._timestamp_after_typical,
                                     return_widget=False)
    self.assertEqual(len(sel), 3)
    self.assertEqual(sel[0], os.path.split(self._single_column_datadir)[-1])
    self.assertEqual(sel[1], os.path.split(self._no_rows_datadir)[-1])
    self.assertEqual(sel[2], os.path.split(self._single_row_datadir)[-1])

    # Test name_filter
    sel = dataexplorer.data_selector(self._data_root,
                                     name_filter="power-sweep",
                                     return_widget=False)
    self.assertEqual(len(sel), 3)

    # Test alphabetical sort order
    sel = dataexplorer.data_selector(self._data_root,
                                     sort_order='alphabetical',
                                     return_widget=False)
    self.assertEqual(sel[0], os.path.split(self._single_column_datadir)[-1])
    self.assertEqual(sel[-1], os.path.split(self._typical_datadir)[-1])

    # Test max_entries
    sel = dataexplorer.data_selector(self._data_root,
                                     max_entries=2,
                                     return_widget=False)
    self.assertEqual(len(sel), 2)


class TestDataExplorerHelpers(unittest.TestCase):
  """ The pure (non-widget) helpers in dataexplorer. """

  @classmethod
  def setUpClass(cls):
    cls._root = tempfile.mkdtemp(prefix='pdata_test_dehelpers_')

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls._root)

  def test_is_valid_pdata_dir(self):
    def datadir(name, tabular_data=None, tabular_data_gz=None, tabular_data_size=None):
      d = os.path.join(self._root, name)
      os.makedirs(d, exist_ok=True)
      if tabular_data is not None:
        with open(os.path.join(d, "tabular_data.dat"), "w") as f:
          f.write(tabular_data)
      if tabular_data_gz is not None:
        with open(os.path.join(d, "tabular_data.dat.gz"), "wb") as f:
          f.write(tabular_data_gz)
      if tabular_data_size is not None:
        with open(os.path.join(d, "tabular_data.dat"), "wb") as f:
          f.write(b"x" * tabular_data_size)
      return name

    # Non-empty tabular_data.dat(.gz) --> valid
    self.assertTrue(dataexplorer.is_valid_pdata_dir(self._root,
      datadir("ok-plain", tabular_data_size=100)))
    self.assertTrue(dataexplorer.is_valid_pdata_dir(self._root,
      datadir("ok-gz", tabular_data_gz=b"123456789")))
    # Empty or missing tabular data --> invalid
    self.assertFalse(dataexplorer.is_valid_pdata_dir(self._root,
      datadir("empty", tabular_data_size=0)))
    self.assertFalse(dataexplorer.is_valid_pdata_dir(self._root,
      datadir("no-dat")))
    self.assertFalse(dataexplorer.is_valid_pdata_dir(self._root,
      datadir("too-small", tabular_data_size=3)))

  def test_get_data_mtime(self):
    d = os.path.join(self._root, "mtime-test")
    os.makedirs(d)
    with open(os.path.join(d, "tabular_data.dat"), "w") as f:
      f.write("123456789")
    t = time.time() - 123
    os.utime(os.path.join(d, "tabular_data.dat"), (t, t))
    self.assertAlmostEqual(
      dataexplorer.get_data_mtime(self._root, "mtime-test"), t, delta=0.01)

    # No tabular data --> fallback
    os.makedirs(os.path.join(self._root, "no-dat"))
    self.assertEqual(dataexplorer.get_data_mtime(self._root, "no-dat"), 0)
    self.assertEqual(dataexplorer.get_data_mtime(self._root, "no-dat",
                                                 fallback_value=42), 42)

  def test_call_with_extra_kwargs(self):
    def f(a, b=1):
      return (a, b)

    self.assertEqual(dataexplorer.call_with_extra_kwargs(f, a=2, b=3, c=4), (2, 3))
    self.assertEqual(dataexplorer.call_with_extra_kwargs(f, a=2, d=5), (2, 1))


class TestSnapshotExplorer(unittest.TestCase):
  """ snapshot_explorer() dropdown behavior.

     Note: without a Jupyter kernel, the Output widget doesn't capture
     output; it goes to stdout, which we capture here. """

  def _select(self, box, selections):
    """Apply dropdown selections one by one; return captured stdout."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      for dd, value in selections:
        dd.value = value
    return buf.getvalue()

  def _close_box(self, box):
    """Close all widgets in the box while the interpreter is still
       running; otherwise their __del__ triggers widget callbacks at
       shutdown, which spews noise (and may fail)."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
      for dd in box.children[0].children:
        dd.close()
      box.children[1].close()
      box.close()

  def test_snapshot_explorer_dict(self):
    snap = { "instruments": { "VNA1": { "power": { "value": -20.0, "unit": "dBm" } } } }
    box = dataexplorer.snapshot_explorer(snap)
    try:
      dropdowns = box.children[0].children
      self.assertEqual(len(dropdowns), 10)  # default max_depth
      self.assertEqual(list(dropdowns[0].options), ["instruments"])

      # Selecting the first level updates the rest, and the rest are
      # auto-selected (qcodes parameter detection included)
      text = self._select(box, [ (dropdowns[0], "instruments") ])
      self.assertEqual(list(dropdowns[1].options), ["VNA1"])
      self.assertEqual(dropdowns[1].value, "VNA1")
      self.assertEqual(dropdowns[2].value, "power")
      self.assertEqual(set(dropdowns[3].options), {"value", "unit"})
      self.assertEqual(dropdowns[3].value, "value")  # qcodes param detected

      # The suggested add_virtual_dimension() call uses the detected
      # unit and the leaf value
      self.assertIn("from_set=['instruments', 'VNA1', 'power', 'value']", text)
      self.assertIn("units='dBm'", text)
      self.assertIn("dtype=float", text)
      self.assertIn("Value = -20.0  @row==0", text)
    finally:
      self._close_box(box)

  def test_snapshot_explorer_max_depth_and_empty(self):
    with self.assertRaises(AssertionError):
      dataexplorer.snapshot_explorer({"a": 1}, max_depth=1)
    with self.assertRaises(AssertionError):
      dataexplorer.snapshot_explorer({})

  def test_snapshot_explorer_list_valued(self):
    snap = {"a": [ {"b": 1.0}, {"b": 2.0} ]}
    box = dataexplorer.snapshot_explorer(snap, max_depth=4)
    try:
      dropdowns = box.children[0].children
      self._select(box, [ (dropdowns[0], "a") ])
      # List-like subsnapshot: options are the list indices
      self.assertEqual(list(dropdowns[1].options), [0, 1])
      self.assertEqual(dropdowns[1].value, 0)  # no qcodes key --> first index
      text = self._select(box, [ (dropdowns[1], 1), (dropdowns[2], "b") ])
      self.assertEqual(list(dropdowns[2].options), ["b"])
      self.assertIn("Value = 2.0  @row==0", text)
    finally:
      self._close_box(box)


class TestBasicPlotAndMonitor(unittest.TestCase):
  """ basic_plot() and monitor_dir() with a headless (Agg) matplotlib
     backend and a real (small) data set. """

  @classmethod
  def setUpClass(cls):
    import matplotlib
    matplotlib.use("Agg")

    from test_utils import resonator_response
    import numpy as np
    from pdata.procedural_data import run_measurement

    cls._root = tempfile.mkdtemp(prefix='pdata_test_basic_plot_')

    freqs = np.linspace(5.9e9, 6.1e9, 11)

    def get_snapshot():
      return {"instruments": {"VNA1": {"power": get_snapshot.power}}}
    get_snapshot.power = -30

    with run_measurement(get_snapshot,
                         columns=[("frequency", "Hz"), "S21"],
                         name='power-sweep',
                         data_base_dir=cls._root) as m:
      m.add_points({"frequency": freqs,
                    "S21": resonator_response(freqs, -30)})
      get_snapshot.power = -20
      m.add_points({"frequency": freqs,
                    "S21": resonator_response(freqs, -20)})

    cls._datadir = os.path.split(m.path())[-1]

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls._root)

  def test_basic_plot_returns_traces(self):
    res = dataexplorer.basic_plot(self._root, self._datadir,
                                  x="frequency", y="S21",
                                  plot_type=None)
    self.assertEqual(set(res.keys()), {"traces", "slow values"})
    # Two sweeps (by direction of frequency), no slow coordinate given
    self.assertEqual(len(res["traces"]), 2)
    self.assertEqual(res["slow values"], [None, None])
    self.assertEqual(len(res["traces"][0][0]), 11)

  def test_basic_plot_line_plot(self):
    import matplotlib.pyplot as plt

    # S21 is complex --> two axes: |S21| and phase
    fig = dataexplorer.basic_plot(self._root, self._datadir,
                                  x="frequency", y="S21",
                                  plot_type="line plot")
    try:
      self.assertEqual(len(fig.axes), 2)
      self.assertEqual(len(fig.axes[0].get_lines()), 2)
      self.assertEqual(len(fig.axes[1].get_lines()), 2)
    finally:
      plt.close(fig)

  def test_basic_plot_heatmap_with_slowcoordinate(self):
    import matplotlib.pyplot as plt

    def preprocessor(d):
      d.add_virtual_dimension("VNA power",
                              from_set=("instruments", "VNA1", "power"),
                              units="dBm")
      return d

    fig = dataexplorer.basic_plot(self._root, self._datadir,
                                  x="frequency", y="S21",
                                  slowcoordinate="VNA power",
                                  preprocessor=preprocessor,
                                  plot_type="heatmap")
    try:
      # Complex y --> two heatmaps, each a pcolormesh (a QuadMesh on
      # ax.collections), plus one colorbar axes each. fig.axes is the
      # four axes in creation order: the two plot axes, then the two
      # colorbars.
      self.assertEqual(len(fig.axes), 4)
      self.assertEqual(len(fig.axes[0].collections), 1)
      self.assertEqual(len(fig.axes[1].collections), 1)
      self.assertIsInstance(fig.axes[0].collections[0],
                             matplotlib.collections.QuadMesh)
      self.assertIsInstance(fig.axes[1].collections[0],
                             matplotlib.collections.QuadMesh)
    finally:
      plt.close(fig)

  def test_basic_plot_asserts_columns(self):
    with self.assertRaises(AssertionError):
      dataexplorer.basic_plot(self._root, self._datadir,
                              x="does_not_exist", y="S21",
                              plot_type=None)

  def test_monitor_dir(self):
    # The infinite polling loop is terminated by a KeyboardInterrupt
    # raised from the (mocked) sleep call.
    import matplotlib.pyplot as plt
    from unittest import mock
    import pdata.analysis.dataexplorer as de

    with mock.patch.object(de.time, "sleep",
                           side_effect=KeyboardInterrupt):
      de.monitor_dir(self._root, "frequency", "S21", poll_period=0)

    # No figures leaked
    self.assertEqual(len(plt.get_fignums()), 0)
