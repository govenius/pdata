
import os
import shutil
import tempfile
import time

import unittest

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
