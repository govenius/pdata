
import logging
import os
import shutil
import tempfile
import time
import datetime
import re

import unittest

import numpy as np
import numpy.random

from pdata.procedural_data import run_measurement
from pdata.analysis.dataview import DataView, PDataSingle

from test_utils import resonator_response, alphabet, _FakeSingle, example_tabular_data

class TestSavingAndAnalysis(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    """ Create some fake data and save it on disk. """

    cls._data_root = tempfile.mkdtemp(prefix=f'pdata_test_{hex(int(np.random.random()*1e8))[2:]}_')
    cls._typical_datadir = None

    freqs = np.linspace(5.9e9, 6.1e9, 41)

    def VNA_instrument():
      """ Fake VNA "instrument" that retuns a list of |S21| that depends on a power parameter. """
      return resonator_response(freqs, VNA_instrument._power)

    VNA_instrument._power = 10. # Initial value

    def get_instrument_snapshot():
      """ Fake snapshot of instrument parameters. """
      snap = {
        'instruments': {
          "VNA1": { "power": VNA_instrument._power, "RBW": 10e3,
                    "freqs": freqs,
                    "random_scalar": np.random.randn(),
                    "random_list": np.random.randn(10).tolist(),
                    "random_ndarray": np.random.randn(10)
                   },
          "voltage_source1": { "V": -1.234, "on": True },
          "voltage_source2": { "V": -5.678, "strange unicode characters": "∰ ᴥ ❽ ⁂" },
        },
        "list": [ "list_value0", {"key": "value"} ]}

      if get_instrument_snapshot.counter % 2 == 0: snap["key_that_gets_removed"] = "value_for_key_that_gets_removed"

      if get_instrument_snapshot.counter > 0: snap["key_that_gets_added"] = "value_for_key_that_gets_added"

      get_instrument_snapshot.counter += 1
      return snap

    get_instrument_snapshot.counter = 0

    # Create typical dataset
    with run_measurement(get_instrument_snapshot,
                         columns = [("frequency", "Hz"),
                                    "S21",
                                    "col with strings",
                                    ("integer column", "apples", str, np.int64),
                                    ("col name +with_-=special/symbols*%", "-&+=%*&/")],
                         name='power-sweep',
                         data_base_dir=cls._data_root) as m:

      cls._typical_datadir = m.path()
      logging.info(f'This info message will (also) end up in log.txt within the data dir {m.path()}.')

      for p in [-30, -20, -10]:
        VNA_instrument._power = p  # <-- this new value gets automatically stored in the data since its in the snapshot
        m.add_points({'frequency': freqs, 'S21': VNA_instrument(),
                      'col with strings': [ alphabet[i%10::-p//10] for i in range(len(freqs)) ],
                      'integer column': [ i*p for i in range(len(freqs)) ],
                      'col name +with_-=special/symbols*%': np.random.randn(len(freqs))})

    time.sleep(0.5)
    cls._timestamp_between_typical_and_single_row_datadirs = time.time()
    time.sleep(1)

    # Create test dataset with a single row
    with run_measurement(get_instrument_snapshot,
                         columns = [("frequency", "Hz"),
                                    "S21"],
                         name='power-sweep',
                         data_base_dir=cls._data_root,
                         log_level=logging.WARNING) as m:

      cls._single_row_datadir = m.path()

      for p in [-30]:
        VNA_instrument._power = p
        m.add_point({'frequency': freqs[0], 'S21': VNA_instrument()[0]})


    # Create test dataset with no data rows
    with run_measurement(get_instrument_snapshot,
                         columns = [("frequency", "Hz"),
                                    "S21"],
                         name='power-sweep',
                         data_base_dir=cls._data_root) as m:

      cls._no_rows_datadir = m.path()

    # Create test dataset with nonstandard/legacy .dat file name
    with run_measurement(get_instrument_snapshot,
                         columns = [("frequency", "Hz"),
                                    "S21"],
                         name='power-sweep',
                         data_base_dir=cls._data_root,
                         compress=False) as m:

      cls._legacy_datadir = m.path()

      for p in [-30]:
        VNA_instrument._power = p
        m.add_points({'frequency': freqs, 'S21': VNA_instrument()})

    shutil.move(os.path.join(cls._legacy_datadir, 'tabular_data.dat'),
                os.path.join(cls._legacy_datadir, 'differently_named_data.dat'))

    # Create test dataset with a single column
    with run_measurement(get_instrument_snapshot,
                         columns = [("frequency", "Hz")],
                         name='single-col',
                         data_base_dir=cls._data_root) as m:

      cls._single_column_datadir = m.path()

      for p in [-30]:
        VNA_instrument._power = p
        m.add_points({'frequency': freqs})

    # Create test dataset with an empty tabular_data.dat file.
    # Resembles the case of an ongoing measurement where add_points()
    # hasn't been called yet.
    with run_measurement(get_instrument_snapshot,
                         columns = [("frequency", "Hz"),
                                    "S21"],
                         name='power-sweep',
                         data_base_dir=cls._data_root,
                         compress=False) as m:

      cls._empty_tabulardat_datadir = m.path()

    with open(os.path.join(cls._empty_tabulardat_datadir, 'tabular_data.dat'), 'w') as f: pass # noqa: F841

  @classmethod
  def tearDownClass(cls):
    #import sys
    #print ('\nTests finished.\nPress enter to delete the test data dir created '
    #       f'in the process: {cls._data_root}')
    #sys.stdin.read(1)
    shutil.rmtree(cls._data_root)

  def test_dataset_files(self):
    original_dir = os.path.abspath('.')
    try:
      os.chdir(self._typical_datadir)

      # Check that we have the files we expect in the data dir
      files = os.listdir('.')

      self.assertTrue("README" in files)
      self.assertTrue("tabular_data.dat.gz" in files)
      self.assertTrue("snapshot.json.gz" in files)
      self.assertTrue("snapshot_diffs.tar.gz" in files)
      self.assertTrue("log.txt" in files)

    finally:
      os.chdir(original_dir)

  def test_reading_data(self):
    """ Read back the data saved on disk using dataview. """
    # Test the short-hand syntax for a single data dir
    d = DataView( PDataSingle(self._typical_datadir) )

    # Test the more common syntax where we pass an array of data objects
    d = DataView([ PDataSingle(self._typical_datadir), ])

    # Check sanity of initial snapshot
    self.assertTrue("VNA1" in d.settings()[0][1]['instruments'].keys())
    self.assertTrue("voltage_source1" in d.settings()[0][1]['instruments'].keys())
    self.assertTrue("voltage_source2" in d.settings()[0][1]['instruments'].keys())

    d.add_virtual_dimension('VNA power', units="dBm", from_set=('instruments', 'VNA1', 'power'))
    d.add_virtual_dimension('voltage source 1 on', dtype=bool, from_set=('instruments', 'voltage_source1', 'on'))
    d.add_virtual_dimension('unicode check', dtype=str, from_set=('instruments', 'voltage_source2', 'strange unicode characters'))

    # Check dimensions and units
    self.assertTrue("frequency" in d.dimensions())
    self.assertEqual(d.units("frequency"), "Hz")
    self.assertTrue("S21" in d.dimensions())
    self.assertEqual(d.units("S21"), "")
    self.assertTrue("VNA power" in d.dimensions())
    self.assertEqual(d.units("VNA power"), "dBm")

    # Check frequencies
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)
    self.assertEqual(len(d["frequency"]), 3*len(expected_freqs))
    self.assertTrue(max(np.abs( np.unique(d["frequency"]) / expected_freqs - 1 )) < 1e-10)
    self.assertTrue(max(np.abs(d["frequency"][:len(expected_freqs)] / expected_freqs - 1)) < 1e-10)
    self.assertTrue(max(np.abs(d["frequency"][-len(expected_freqs):] / expected_freqs - 1)) < 1e-10)

    # Check "col with strings": [ alphabet[i%10::-p//10] for i in range(len(freqs)) ]
    self.assertTrue("col with strings" in d.dimensions())
    self.assertEqual(d.units("col with strings"), "")
    self.assertEqual(d["col with strings"][0], "adgjmpsvy")
    self.assertEqual(d["col with strings"][1], "behknqtwz")
    self.assertEqual(d["col with strings"][13], "dgjmpsvy")
    self.assertEqual(d["col with strings"][-2], "jklmnopqrstuvwxyz")
    self.assertEqual(d["col with strings"][-1], "abcdefghijklmnopqrstuvwxyz")
    self.assertTrue(all( alphabet[(i%len(expected_freqs))%10::3 - i//len(expected_freqs)] == s for i,s in enumerate(d["col with strings"]) ))

    # Check integer column: [ i*p for i in range(len(freqs)) ]
    self.assertTrue("integer column" in d.dimensions())
    self.assertEqual(d.units("integer column"), "apples")
    self.assertTrue(d["integer column"].dtype in [ int, np.int64, np.int32 ])
    self.assertEqual(d["integer column"][0], 0)
    self.assertEqual(d["integer column"][1], -30)
    self.assertEqual(d["integer column"][2], -60)
    self.assertTrue(all( (i%len(expected_freqs)) * (-30 + 10*(i//len(expected_freqs))) == v for i,v in enumerate(d["integer column"]) ))

    # Check handling of unicode characters
    self.assertTrue(all( x == "∰ ᴥ ❽ ⁂" for x in d["unicode check"] ))

    # Check S21
    self.assertEqual(len(d["S21"]), len(d["frequency"]))

    expected_S21 = resonator_response(expected_freqs, -30)
    self.assertTrue(max(np.abs(d["S21"][:len(expected_freqs)] / expected_S21 - 1)) < 1e-10)

    expected_S21 = resonator_response(expected_freqs, -10)
    self.assertTrue(max(np.abs(d["S21"][-len(expected_freqs):] / expected_S21 - 1)) < 1e-10)

    # Check VNA power virtual column
    self.assertEqual(len(d["VNA power"]), len(d["frequency"]))

    expected_VNA_powers = [-30, -20, -10]
    self.assertTrue(max(np.abs(d["VNA power"][:len(expected_freqs)] / expected_VNA_powers[0] - 1)) < 1e-10)
    self.assertTrue(max(np.abs(d["VNA power"][-len(expected_freqs):] / expected_VNA_powers[-1] - 1)) < 1e-10)

    # Check that we can parse "key_that_gets_added". It's not there in
    # the initial snapshot that's created when run_measurement() is
    # callled, but is added by the time add_points() is first called.
    d.add_virtual_dimension('key that gets added', dtype=str, from_set=('key_that_gets_added',))
    self.assertEqual(d['key that gets added'][0], "value_for_key_that_gets_added")
    self.assertTrue(all(v == d['key that gets added'][0] for v in d['key that gets added'] ))

    # Check DataView HTML representation
    html = d._repr_html_()
    self.assertGreater(len(html), 1000)
    self.assertLess(len(html), 1e6)

    # For the rest of the checks of the HTML, ignore all whitespace
    html = re.sub(r"\s+", "", html, flags=re.UNICODE)

    self.assertTrue(html.startswith(re.sub(r"\s+", "", """<div>
<svg style="position: absolute; width: 0; height: 0; overflow: hidden">
<defs>
<symbol id="icon-database" viewBox="0 0 32 32">
<path d="M16 0c-8.837 0-16 2.239-16 5v4c0 2.761 7.163 5 16 5s16-2.239 16-5v-4c0-2.761-7.163-5-16-5z"></path>
 """, flags=re.UNICODE)))

    self.assertTrue(html.endswith(re.sub(r"\s+", "", """
              </ul></div></li>
  </ul>
</div>
</div>
""", flags=re.UNICODE)))

    # Check conversion to xarray
    xa = d.to_xarray([ "S21", "data_source" ], coords=[ "frequency", "VNA power" ])
    self.assertTrue(all(xa.coords["frequency"] == expected_freqs))
    self.assertTrue(all(xa.coords["VNA_power"] == [-30., -20., -10.]))
    self.assertTrue(all(xa.sel(VNA_power=-30) == d["S21"][:len(expected_freqs)] ))
    self.assertTrue(all(xa.sel(VNA_power=-10) == d["S21"][-len(expected_freqs):] ))
    self.assertTrue(all(s.strip(')').endswith(self._typical_datadir) for s in xa.data_source.to_numpy().reshape((-1,)) ))
    self.assertTrue(xa.S21.attrs["data_source"].strip(')').endswith(self._typical_datadir))

    # Check coarse grained xarray
    xa = d.to_xarray("S21", coords=[ "frequency", "VNA power" ], coarse_graining={"frequency": 11e6})
    self.assertTrue(xa.coords["frequency"][0] == expected_freqs[0])
    self.assertTrue(all(xa.coords["frequency"][1:] == expected_freqs[1::3]))
    self.assertTrue(all(xa.coords["VNA_power"] == [-30., -20., -10.]))
    self.assertTrue(xa.S21.attrs["data_source"].strip(')').endswith(self._typical_datadir))

    # Check conversion to xarray with function spec
    xa = d.to_xarray(("S21", ("scaled_S21", lambda dd: 10*dd["S21"], '')), coords=[ "frequency", "VNA power" ])
    self.assertTrue(all(xa.coords["frequency"] == expected_freqs))
    self.assertTrue(all(xa.coords["VNA_power"] == [-30., -20., -10.]))
    self.assertTrue(all(xa.scaled_S21.sel(VNA_power=-30) == 10*d["S21"][:len(expected_freqs)] ))
    self.assertTrue(all(xa.scaled_S21.sel(VNA_power=-10) == 10*d["S21"][-len(expected_freqs):] ))
    self.assertTrue(xa.scaled_S21.attrs["data_source"].strip(')').endswith(self._typical_datadir))

  def test_reading_data_with_comments(self):
    """ Check that parse_comments=True also works. """
    # Test reading the data with parse_comments=True. Not the best data set since it has no such comments...
    d = DataView([ PDataSingle(self._typical_datadir, parse_comments=True), ])

    # Check frequencies
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)
    self.assertEqual(len(d["frequency"]), 3*len(expected_freqs))
    self.assertTrue(max(np.abs( np.unique(d["frequency"]) / expected_freqs - 1 )) < 1e-10)
    self.assertTrue(max(np.abs(d["frequency"][:len(expected_freqs)] / expected_freqs - 1)) < 1e-10)
    self.assertTrue(max(np.abs(d["frequency"][-len(expected_freqs):] / expected_freqs - 1)) < 1e-10)

  def test_reading_legacy_dat_file(self):
    """ Read data from a .dat file with a nonstandard name. """
    # Test reading the data using DataView
    d = DataView([ PDataSingle(self._legacy_datadir), ])

    # Check frequencies
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)
    self.assertEqual(len(d["frequency"]), len(expected_freqs))
    self.assertTrue(max(np.abs( np.unique(d["frequency"]) / expected_freqs - 1 )) < 1e-10)

  def test_reading_single_row_data(self):
    """ Read a data set containing just a single row. """
    # Test reading the data using DataView
    d = DataView([ PDataSingle(self._single_row_datadir), ])

    # Check frequencies
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)[:1]
    self.assertEqual(len(d["frequency"]), len(expected_freqs))
    self.assertTrue(max(np.abs( np.unique(d["frequency"]) / expected_freqs - 1 )) < 1e-10)

  def test_reading_single_column_data(self):
    """ Read a data set containing just a single column. """
    # Test reading the data using DataView
    d = DataView([ PDataSingle(self._single_column_datadir), ])

    # Check frequencies
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)
    self.assertEqual(len(d["frequency"]), len(expected_freqs))
    self.assertTrue(max(np.abs( np.unique(d["frequency"]) / expected_freqs - 1 )) < 1e-10)

  def test_reading_no_rows_data(self):
    """ Read a data set containing no data rows. """
    for d in [ DataView([ PDataSingle(self._no_rows_datadir), ]),
               DataView(PDataSingle(self._no_rows_datadir)) ]:
      self.assertEqual(set(d.dimensions()), set(['S21', 'frequency', 'data_source']))
      self.assertEqual(d["frequency"].size, 0)

  def test_reading_empty_tabular_data(self):
    """ Read a data set containing an empty tabular_data.dat. """
    d = DataView([ PDataSingle(self._empty_tabulardat_datadir), ])
    self.assertEqual(d.dimensions(), ['data_source'])
    d = DataView(PDataSingle(self._empty_tabulardat_datadir))
    self.assertEqual(d.dimensions(), ['data_source'])

  def test_reading_data_with_different_columns(self):
    """ Read data sets containing different columns into a single DataView. """
    # Test reading the data using DataView
    d = DataView([ PDataSingle(self._typical_datadir), PDataSingle(self._single_column_datadir) ])

    # Check frequencies
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)
    self.assertEqual(len(d["frequency"]), 4*len(expected_freqs))
    self.assertTrue(max(np.abs( np.unique(d["frequency"][:41]) / expected_freqs - 1 )) < 1e-10)

  def test_divide_into_sweeps_and_masking(self):
    """ Test divide_into_sweeps(). """
    # Test reading the data using DataView
    d = DataView([ PDataSingle(self._typical_datadir), ])
    d.add_virtual_dimension('VNA power', units="dBm", from_set=('instruments', 'VNA1', 'power'))
    d.add_virtual_dimension('voltage source 1 on', dtype=bool, from_set=('instruments', 'voltage_source1', 'on'))

    def check_correctness(s, correct_sweeps=[slice(0, 41, None), slice(41, 82, None), slice(82, 123, None)]):
      self.assertEqual(len(s), len(correct_sweeps))
      self.assertTrue(all( sweep == sweep_correct for sweep, sweep_correct in zip(s, correct_sweeps) ))

    check_correctness(d.divide_into_sweeps("frequency", use_sweep_direction=True))
    check_correctness(d.divide_into_sweeps("VNA power", use_sweep_direction=False))

    # Test autodetection of use_sweep_direction
    check_correctness(d.divide_into_sweeps("frequency"))
    check_correctness(d.divide_into_sweeps("VNA power"))

    # Test using a string column
    check_correctness(d.divide_into_sweeps("data_source"),
                      correct_sweeps=[slice(0, 123, None)])

    # Test using a boolean column
    check_correctness(d.divide_into_sweeps("voltage source 1 on"),
                      correct_sweeps=[slice(0, 123, None)])

    # Test the corner case that we have only one sweep
    d.mask_rows(slice(0, 41, None), unmask_instead=True)
    check_correctness(d.divide_into_sweeps("frequency"), [ slice(0, 41, None) ])
    check_correctness(d.divide_into_sweeps("VNA power"), [ slice(0, 41, None) ])

    # Check that the frequencies are also what we expect, after masking
    expected_freqs = np.linspace(5.9e9, 6.1e9, 41)
    self.assertEqual(len(d["frequency"]), len(expected_freqs))
    self.assertTrue(max(np.abs(d["frequency"] / expected_freqs - 1)) < 1e-10)

    # Test the corner case that we have only one point
    d.mask_rows(slice(0, 1, None), unmask_instead=True)
    self.assertEqual(len(d["frequency"]), 1)
    self.assertTrue(max(np.abs(d["frequency"] / expected_freqs[:1] - 1)) < 1e-10)
    check_correctness(d.divide_into_sweeps("frequency"), [ slice(0, 1, None) ])
    check_correctness(d.divide_into_sweeps("VNA power"), [ slice(0, 1, None) ])

    # Test removing rows permanently
    d.remove_masked_rows_permanently()
    self.assertEqual(len(d["frequency"]), 1)
    self.assertTrue(max(np.abs(d["frequency"] / expected_freqs[:1] - 1)) < 1e-10)
    check_correctness(d.divide_into_sweeps("frequency"), [ slice(0, 1, None) ])
    check_correctness(d.divide_into_sweeps("VNA power"), [ slice(0, 1, None) ])

  def test_json_export(self):
    """ Test that exporting the dataview object to JSON works. """
    # Test reading the data using DataView
    d = DataView([ PDataSingle(self._typical_datadir), ])
    import json
    from pdata.helpers import NumpyJSONEncoder
    json.dumps({col: d[col] for col in d.dimensions()}, cls=NumpyJSONEncoder)

  def test_tabular_data_header_parsing(self):
    """Test that parsing tabular data header works as expected, also for
       legacy formats."""
    self.assertTrue(isinstance(PDataSingle._parse_timestamp('2017-12-06 09:15:40.123'), float))

    for version in [ "qcodes legacy",
                     "legacy variant 1",
                     "pre-v1",
                     "v1.0.0" ]:

      if version in ["qcodes legacy", "legacy variant 1", "pre-v1"]:
        expected_name = [ "frequency", "S21", "col name +with_-=special/symbols*%" ]
        expected_units = [ "Hz", "",  "-&+=%*&/"]
        expected_dtype = [ numpy.float64, numpy.float64,  numpy.float64]
      else:
        expected_name = [ "frequency", "S21", "col with strings", "col name +with_-=special/symbols*%" ]
        expected_units = [ "Hz", "", "",  "-&+=%*&/"]
        expected_dtype = [ numpy.float64, numpy.complex128, str, numpy.float64]

      for binary_mode in [True, False]:
        f = example_tabular_data(version, file_object=True, binary_mode=binary_mode)
        f.seek(0); header = PDataSingle._extract_header(f, parse_all_comments=True)
        f.seek(0); header = PDataSingle._extract_header(f, parse_all_comments=False)
        column_names, units = PDataSingle._parse_columns_from_header(header["table_header"])
        dtypes, converters = PDataSingle._parse_dtypes_from_header(header["table_header"], convert_timestamps=True)

        for i in range(3):
          self.assertEqual(expected_name[i], column_names[i])
          if version not in ["qcodes legacy", "legacy variant 1"]:
            self.assertEqual(expected_units[i], units[i])
          if version in [ "v1.0.0" ]:
            self.assertEqual(expected_dtype[i], dtypes[i])

        # Also test inference from data
        inferred_dtypes, inferred_converters = PDataSingle._infer_dtypes_from_first_data_row(header["first_data_row"],
                                                                                             convert_timestamps=True)

  def test_tabular_data_footer_parsing(self):
    """Test that parsing tabular data footer works as expected, also for
       legacy formats."""

    # Test some corner cases
    footer = PDataSingle._parse_footer("Measurement ended at 2023-01-22 13:07:44.551944\n"
                                       "Snapshot diffs preceding rows (0-based index): ")
    self.assertEqual(len(footer["snapshot_diffs_preceding_rows"]), 0)

    footer = PDataSingle._parse_footer("Measurement ended at 2023-01-22 13:07:44.551944\n"
                                       "Snapshot diffs preceding rows (0-based index): 11")
    self.assertTrue(all(i==j for i,j in zip(footer["snapshot_diffs_preceding_rows"], [ 11 ]) ))

    # Test older data format versions too
    for version in [ "qcodes legacy",
                     "legacy variant 1",
                     "pre-v1",
                     "v1.0.0" ]:

      for binary_mode in [True, False]:
        f = example_tabular_data(version, file_object=True, binary_mode=binary_mode)
        f.readlines(); raw_footer = PDataSingle._extract_footer(f)
        footer = PDataSingle._parse_footer(raw_footer)

        if version in ["qcodes legacy", "legacy variant 1", "pre-v1"]:
          # No footer expected
          self.assertEqual(raw_footer.strip(), "")
          self.assertEqual(footer["raw_footer"], raw_footer)
          continue

        expected_ended_at = datetime.datetime.strptime("2023-01-22 13:07:44.551944", '%Y-%m-%d %H:%M:%S.%f')
        self.assertEqual((footer["measurement_ended_at"] - expected_ended_at).seconds, 0)

        expected_diff_rows = [ 0,41,82 ]
        self.assertTrue(all(i==j for i,j in zip(footer["snapshot_diffs_preceding_rows"], expected_diff_rows) ))

  def test_jsondiff_format_consistency(self):
    """Test that jsondiffr.diff() produces output compliant with pdata on disk fomat."""
    import jsondiffr
    import json

    snap0 = {"a": 0, "b": {"ba": 1, "bb": 2}}
    snap1 = {"a": 0, "b": {"ba": 1, "bb": 3}}
    d = json.loads(jsondiffr.diff(json.dumps(snap0), json.dumps(snap1)))
    #self.assertEqual(d, {'b': {'bb': 3}}) # jsondiff 2.1.2 produces this
    self.assertEqual(d, {'b': {'bb': {'$replace': 3}}})

    snap0 = {"a": 0, "b": {"ba": 1, "bb": 2}}
    snap1 = {"a": 0, "b": {"ba": 4, "bb": 3}}
    d = json.loads(jsondiffr.diff(json.dumps(snap0), json.dumps(snap1)))
    #self.assertEqual(d, {'b': {"ba": 4, 'bb': 3}}) # jsondiff 2.1.2 produces this
    self.assertEqual(d, {'b': {'$replace': {"ba": 4, 'bb': 3}}})

    snap0 = {"a": 0, "b": [{"ba": 1, "bb": 2}]}
    snap1 = {"a": 0, "b": [{"ba": 4, "bb": 2}]}
    d = json.loads(jsondiffr.diff(json.dumps(snap0), json.dumps(snap1)))
    #self.assertEqual(d, {'b': {0: {'ba': 4}}}) # jsondiff 2.1.2 produces this
    self.assertEqual(d, {'b': {'$replace': [{'ba': 4, 'bb': 2}]}})

    snap0 = {"a": 0, "b": {"ba": 1, "bb": 2}}
    snap1 = {"a": 0, "b": {"bb": 3}}
    d = json.loads(jsondiffr.diff(json.dumps(snap0), json.dumps(snap1)))
    #self.assertEqual(d, {'b': {'bb': 3, '$delete': ['ba']}}) # jsondiff 2.1.2 produces this
    self.assertEqual(d, {'b': {'$replace': {'bb': 3}}})

    snap0 = {"a": 0, "b": {"ba": 1, "bb": 2}}
    snap1 = {"a": 0, "b": {"bb": 2}}
    d = json.loads(jsondiffr.diff(json.dumps(snap0), json.dumps(snap1)))
    self.assertEqual(d, {'b': {'$delete': ['ba']}})

    snap0 = {"a": 0, "b": {"ba": 1, "bb": 2}}
    snap1 = {"a": 0, "b": {}}
    d = json.loads(jsondiffr.diff(json.dumps(snap0), json.dumps(snap1)))
    self.assertEqual(d, {'b': {'$replace': {}}}) # jsondiff 2.1.2 produces this


class TestVirtualDimension(unittest.TestCase):
  """ add_virtual_dimension() branches and removal, not exercised by the
     main reading tests (which only use from_set). """

  def _dv(self):
    return DataView(_FakeSingle({"x": np.arange(6, dtype=float)},
                                units={"x": ""}))

  def test_comment_regex(self):
    d = DataView(_FakeSingle({"x": np.arange(6.0)},
                             comments=[(0, "power 10"), (3, "power 20")]))
    d.add_virtual_dimension("pwr", units="dBm",
                            comment_regex="power ([0-9]+)", dtype=float)
    self.assertEqual(list(d["pwr"]), [10.0]*3 + [20.0]*3)

  def test_comment_regex_with_preparser(self):
    d = DataView(_FakeSingle({"x": np.arange(6.0)},
                             comments=[(0, "gain 3x"), (3, "gain 5x")]))
    d.add_virtual_dimension("gain", comment_regex="gain ([0-9]+)x",
                            dtype=float, preparser=int)
    self.assertEqual(list(d["gain"]), [3.0]*3 + [5.0]*3)

  def test_fn_cached(self):
    d = self._dv()
    d.add_virtual_dimension("dbl", fn=lambda dv: 2.0*dv["x"])
    self.assertEqual(list(d["dbl"]), [0, 2, 4, 6, 8, 10])

  def test_fn_uncached(self):
    d = self._dv()
    d.add_virtual_dimension("dbl", fn=lambda dv: 2.0*dv["x"],
                            cache_fn_values=False)
    self.assertEqual(list(d["dbl"]), [0, 2, 4, 6, 8, 10])

  def test_arr(self):
    d = self._dv()
    d.add_virtual_dimension("tag", arr=["a", "b", "c", "d", "e", "f"])
    self.assertEqual(list(d["tag"]), ["a", "b", "c", "d", "e", "f"])

  def test_return_result(self):
    d = self._dv()
    out = d.add_virtual_dimension("tmp", arr=np.arange(6.0), return_result=True)
    self.assertEqual(list(out), [0, 1, 2, 3, 4, 5])
    self.assertNotIn("tmp", d.dimensions())  # not registered

  def test_remove_virtual_dimension(self):
    d = self._dv()
    d.add_virtual_dimension("dbl", fn=lambda dv: 2.0*dv["x"])
    self.assertIn("dbl", d.dimensions())
    d.remove_virtual_dimension("dbl")
    self.assertNotIn("dbl", d.dimensions())
    # removing a missing dimension only logs a warning, does not raise
    d.remove_virtual_dimension("does_not_exist")

  def test_remove_virtual_dimensions(self):
    d = self._dv()
    d.add_virtual_dimension("a", fn=lambda dv: dv["x"])
    d.add_virtual_dimension("b", fn=lambda dv: dv["x"] + 1)
    d.remove_virtual_dimensions()
    self.assertNotIn("a", d.dimensions())
    self.assertNotIn("b", d.dimensions())
    self.assertIn("x", d.dimensions())  # real column survives


class TestMaskAPI(unittest.TestCase):
  """ DataView mask / sweep / single-value-parameter API. """

  def _dv(self, n=6):
    return DataView(_FakeSingle({"x": np.arange(n, dtype=float)}))

  def test_push_pop_mask(self):
    d = self._dv()
    d.push_mask([True, True, False, False, False, False])  # mask rows 0,1
    self.assertEqual(list(d.mask()), [True, True, False, False, False, False])
    popped = d.pop_mask()
    self.assertEqual(list(d.mask()), [False]*6)  # previous mask restored
    self.assertEqual(list(popped), [True, True, False, False, False, False])

  def test_pop_empty_stack_raises(self):
    with self.assertRaises(Exception):
      self._dv().pop_mask()

  def test_continuous_ranges(self):
    d = self._dv(5)
    d.mask_rows([False, True, True, False, False])  # mask rows 1,2
    self.assertEqual(list(d.continuous_ranges()), [(0, 1), (3, 5)])
    self.assertEqual(list(d.continuous_ranges(masked_ranges=True)), [(1, 3)])
    # a mask touching both ends
    d2 = self._dv(4)
    d2.mask_rows([True, False, False, True])  # mask rows 0,3
    self.assertEqual(list(d2.continuous_ranges(masked_ranges=True)), [(0, 1), (3, 4)])
    self.assertEqual(list(d2.continuous_ranges()), [(1, 3)])

  def test_mask_sweeps(self):
    x = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]  # 3 monotonic sweeps of 4
    d = DataView(_FakeSingle({"x": x}))
    d.mask_sweeps("x", 1)  # mask the middle sweep
    self.assertEqual(list(d["x"]), [0, 1, 2, 3, 0, 1, 2, 3])
    self.assertEqual(list(d.mask()), [False]*4 + [True]*4 + [False]*4)

    d = DataView(_FakeSingle({"x": x}))
    d.mask_sweeps("x", slice(1,None))  # mask all but first sweep
    self.assertEqual(list(d["x"]), [0, 1, 2, 3])
    self.assertEqual(list(d.mask()), [False]*4 + [True]*4 + [True]*4)

  def test_unmask_sweeps(self):
    x = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    d = DataView(_FakeSingle({"x": x}))
    d.unmask_sweeps("x", 1)  # keep only the middle sweep
    self.assertEqual(list(d["x"]), [0, 1, 2, 3])
    self.assertEqual(list(d.mask()), [True]*4 + [False]*4 + [True]*4)

    d = DataView(_FakeSingle({"x": x}))
    d.unmask_sweeps("x", slice(1,None))  # keep all but first sweep
    self.assertEqual(list(d["x"]), [0, 1, 2, 3, 0, 1, 2, 3])
    self.assertEqual(list(d.mask()), [True]*4 + [False]*4 + [False]*4)

  def test_single_valued_parameter(self):
    d = self._dv()
    d.add_virtual_dimension("const", arr=np.full(6, 7.0))
    self.assertEqual(d.single_valued_parameter("const"), 7.0)
    with self.assertRaises(AssertionError):
      d.single_valued_parameter("x")  # not single valued

  def test_all_single_valued_parameters(self):
    d = self._dv()
    d.add_virtual_dimension("const", arr=np.full(6, 7.0))
    params = d.all_single_valued_parameters()
    self.assertEqual(params["const"], 7.0)
    self.assertNotIn("x", params)  # distinct values -> excluded

