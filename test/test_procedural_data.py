
import datetime
import os
import shutil
import tempfile
from types import SimpleNamespace

import unittest

import numpy as np

import pdata.jupyter_helpers
import pdata.procedural_data as procedural_data
from pdata.procedural_data import (Measurement, run_measurement,
                                   abort_measurements, abort_signal_file)


class TestMeasurement(unittest.TestCase):
  """ Measurement column specs, begin()/end() corner cases, dtype and
     formatter inference, manual aborts, and Jupyter-related extras. """

  @classmethod
  def setUpClass(cls):
    cls._root = tempfile.mkdtemp(prefix='pdata_test_procedural_')

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls._root)

  def setUp(self):
    # Remove a stale abort signal from a previous run, if any
    if os.path.exists(abort_signal_file):
      os.remove(abort_signal_file)

  def tearDown(self):
    if os.path.exists(abort_signal_file):
      os.remove(abort_signal_file)

  def test_column_spec_variants(self):
    # string, 2-tuple, 3-tuple, and 4-tuple column specs
    m = Measurement([ "c0",
                      ("c1", "u1"),
                      ("c2", "u2", str),
                      ("c3", "u3", None, np.float64) ])
    self.assertEqual(m._columns, ["c0", "c1", "c2", "c3"])
    self.assertEqual(m._units, ["", "u1", "u2", "u3"])
    self.assertEqual(m._formatters, [None, None, str, None])
    self.assertEqual(m._dtypes, [None, None, None, np.float64])

  def test_column_spec_invalid_length(self):
    with self.assertRaises(Exception):
      Measurement([ ("c1", "u1", None, None, "too many") ])

  def test_column_spec_invalid_chars(self):
    with self.assertRaises(AssertionError):
      Measurement([ "bad$name" ])
    with self.assertRaises(AssertionError):
      Measurement([ ("c1", "bad$unit") ])

  def test_begin_twice_raises(self):
    m = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=os.path.join(self._root, "m1"))
    m.begin()
    try:
      with self.assertRaises(AssertionError):
        m.begin()
    finally:
      m.end()

  def test_begin_creates_unique_dir(self):
    target = os.path.join(self._root, "m2")
    m1 = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=target)
    m1.begin(); m1.add_points({"x": [1.0]}); m1.end()

    # The target dir already exists --> a number is appended
    m2 = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=target)
    m2.begin()
    try:
      self.assertEqual(m2.path(), os.path.join(self._root, "m2_2"))
    finally:
      m2.end()

  def test_begin_auto_target_dir_name(self):
    # Without an explicit target dir, one is generated from the current time
    orig_cwd = os.getcwd()
    try:
      os.chdir(self._root)
      m = Measurement([ "x" ], get_snapshot=lambda: {})
      m.begin()
      try:
        self.assertTrue(os.path.basename(m.path()).startswith("20"))
        self.assertTrue(os.path.isdir(m.path()))
      finally:
        m.end()
    finally:
      os.chdir(orig_cwd)

  def test_dtype_and_formatter_inference(self):
    with run_measurement(lambda: {"a": 1},
                         columns=[ ("f", ""), ("cx", ""), ("dt", ""), ("s", ""), ("lst", "") ],
                         name='inference-test',
                         data_base_dir=self._root,
                         compress=False) as m:
      m.add_points({"f": [1.5],
                    "cx": [1.0+2.0j],
                    "dt": [datetime.datetime(2023, 1, 22, 13, 7, 44, 540987)],
                    "s": ["hi"],
                    "lst": [[1, 2, 3]]})

    with open(os.path.join(m.path(), "tabular_data.dat")) as f:
      header = f.read()

    # dtypes are recorded in the header, and a list first row triggers a
    # warning (but still uses the str formatter)
    self.assertIn("Column dtypes: builtins.float\tbuiltins.complex\tdatetime.datetime\t"
                  "builtins.str\tbuiltins.list", header)

    # Check the inferred formatters' output in the first data row
    row = [ l for l in header.split("\n") if l and not l.startswith("#") ][0]
    self.assertEqual(row, "1.500000000000000e+00\t"
                          "1.000000000000000e+00+2.000000000000000e+00j\t"
                          "2023-01-22 13:07:44.540987\t"
                          "hi\t"
                          "[1, 2, 3]")

  def test_manual_abort(self):
    m = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=os.path.join(self._root, "m3"))

    # An abort signal created after initialization aborts the measurement
    abort_measurements()
    with self.assertRaises(Exception):
      m._check_for_manual_abort()
    os.remove(abort_signal_file)

    # A signal that already exists at initialization is remembered as the
    # initial state; only a newer signal aborts.
    abort_measurements()
    m2 = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=os.path.join(self._root, "m4"))
    m2._check_for_manual_abort()  # no abort
    abort_measurements()
    with self.assertRaises(Exception):
      m2._check_for_manual_abort()

  def test_ipython_input_history(self):
    m = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=os.path.join(self._root, "m5"))
    m.begin()
    try:
      # Outside IPython, no history file is written
      self.assertFalse(os.path.exists(os.path.join(m.path(), "input-history")))

      # Simulate an IPython session with a non-empty input history
      hist = SimpleNamespace(history_manager=SimpleNamespace(
        input_hist_parsed=["cell one", "cell two", "cell three"]))
      orig = getattr(procedural_data, "get_ipython", None)
      procedural_data.get_ipython = lambda: hist
      try:
        m._save_ipython_input_history(max_cells=2)
      finally:
        if orig is not None:
          procedural_data.get_ipython = orig
        else:
          del procedural_data.get_ipython

      with open(os.path.join(m.path(), "input-history")) as f:
        content = f.read()
      self.assertNotIn("cell one", content)  # only the max_cells most recent
      self.assertIn("cell two", content)
      self.assertIn("cell three", content)
    finally:
      m.end()

  def test_copy_jupyter_notebook(self):
    m = Measurement([ "x" ], get_snapshot=lambda: {}, target_dir=os.path.join(self._root, "m6"),
                     omit_notebook_copy=False)
    m.begin()
    try:
      # Not running in Jupyter --> nothing happens
      orig_get = pdata.jupyter_helpers.get_notebook_name
      pdata.jupyter_helpers.get_notebook_name = lambda: None
      try:
        m._copy_jupyter_notebook()
      finally:
        pdata.jupyter_helpers.get_notebook_name = orig_get

      # Running in Jupyter --> the notebook is saved and copied
      nb = os.path.join(self._root, "test.ipynb")
      with open(nb, "w") as f: f.write("{}")
      saved = []
      orig_save = pdata.jupyter_helpers.save_notebook
      pdata.jupyter_helpers.save_notebook = lambda: saved.append(True)
      pdata.jupyter_helpers.get_notebook_name = lambda: nb
      try:
        m._copy_jupyter_notebook()
      finally:
        pdata.jupyter_helpers.save_notebook = orig_save
        pdata.jupyter_helpers.get_notebook_name = orig_get
      self.assertEqual(saved, [True])
      self.assertTrue(os.path.exists(os.path.join(m.path(), "test.ipynb")))

      # A failure to find the notebook is logged, not raised
      pdata.jupyter_helpers.get_notebook_name = \
        lambda: (_ for _ in ()).throw(IOError("Not in Jupyter"))
      try:
        m._copy_jupyter_notebook()  # should not raise
      finally:
        pdata.jupyter_helpers.get_notebook_name = orig_get
    finally:
      m.end()
