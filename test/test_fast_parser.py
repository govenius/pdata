
import io
import datetime

import unittest

import numpy as np

from pdata.analysis.dataview import PDataSingle
from pdata.analysis.fast_parser import tabular_data_parser as tdp

from test_utils import example_tabular_data

class TestFastParser(unittest.TestCase):

  def get_single_col_single_val(self, cols):
    self.assertEqual(len(cols.keys()), 1)
    self.assertEqual(len(cols["col0"]), 1)
    return cols["col0"][0]

  def assert_float_equality(self, float0, float1):
    ma = np.abs([ float0, float1 ]).max()
    mi = np.abs([ float0, float1 ]).min()

    if np.isnan(float0) or np.isnan(float1):
      self.assertEqual(np.isnan(float0), np.isnan(float1))
    elif not (np.isfinite(float0) and np.isfinite(float1)):
      self.assertEqual(np.isfinite(float0), np.isfinite(float1))
      self.assertEqual(float0 > 0, float1 > 0)
    elif mi <= np.finfo(float).tiny: # At least one number is near zero
      self.assertTrue(ma <= np.finfo(float).tiny) # The other one should be near zero too
    else: # "normal" case --> check for difference in percent
      self.assertTrue(np.abs(float1/float0 - 1) < 100*np.finfo(float).eps)

  def assert_complex_equality(self, compl0, real, imag):
    self.assert_float_equality(compl0.real, real)
    self.assert_float_equality(compl0.imag, imag)

  def test_int_parsing(self):
    cases = [
      (b"314", 314),
      (b"-314", -314),
      (b"-1", -1),
      (b"0", 0),
      (b"1", 1),
      (b"314159265358979323", 314159265358979323),
      (b"-314159265358979323", -314159265358979323),
    ]
    for text, expected in cases:
      with self.subTest(text=text):
        self.assertEqual(self.get_single_col_single_val(
          tdp.parse_tabular_data(text + b"\n", dtypes=[int]) ),
          expected)

  def test_float_parsing(self):
    # (input text, expected value)
    cases = [
      # Standard cases
      (b"3.14159265359e0", 3.14159265359),
      (b"3.14159265359", 3.14159265359),
      (b"6.93147180560e-1", 6.93147180560e-1),
      (b"6.93147180560e-30", 6.93147180560e-30),
      (b"6.93147180560e30", 6.93147180560e30),
      # Integers
      (b"314", 314.),
      (b"314e0", 314.),
      # Zeros
      (b"0.0", 0.),
      (b"-0.0", -0.),
      (b"0", 0.),
      (b"-0", -0.),
      # More sig. figs than double precision can hold (~16)
      (b"3.1415926535897932384626433e0", 3.1415926535897932384626433),
      # NaN's, inf's
      (b"nan", np.nan),
      (b"NAN", np.nan),
      (b"NaN", np.nan),
      (b"inf", np.inf),
      (b"INF", np.inf),
      (b"-inf", -np.inf),
    ]
    for text, expected in cases:
      with self.subTest(text=text):
        self.assert_float_equality(self.get_single_col_single_val(
          tdp.parse_tabular_data(text + b"\n", dtypes=[float]) ),
          expected)

  def test_complex_parsing(self):
    # (input text, expected real, expected imag)
    cases = [
      # Standard cases
      (b"3.14159265359e0+6.93147180560e-1j", 3.14159265359, 6.93147180560e-1),
      (b"3.14159265359e0-6.93147180560e-1j", 3.14159265359, -6.93147180560e-1),
      (b"-3.14159265359e0-6.93147180560e-1j", -3.14159265359, -6.93147180560e-1),
      (b"-3.14159265359e0+6.93147180560e-1j", -3.14159265359, 6.93147180560e-1),
      (b"3.14159265359e0+123j", 3.14159265359, 123.),
      # Implicitly zero real or imag part
      (b"3.14159265359e0", 3.14159265359, 0),
      (b"3.14159265359e0j", 0., 3.14159265359),
      # NaN's, inf's
      (b"nan-6.93147180560e-1j", np.nan, -6.93147180560e-1),
      (b"3.14159265359e0+nanj", 3.14159265359, np.nan),
      (b"nan+nanj", np.nan, np.nan),
      (b"inf-6.93147180560e-1j", np.inf, -6.93147180560e-1),
      (b"3.14159265359e0+infj", 3.14159265359, np.inf),
      (b"inf+infj", np.inf, np.inf),
      (b"-inf-infj", -np.inf, -np.inf),
    ]
    for text, real, imag in cases:
      with self.subTest(text=text):
        self.assert_complex_equality(self.get_single_col_single_val(
          tdp.parse_tabular_data(text + b"\n", dtypes=[complex]) ),
          real, imag)

  def test_multiple_cols_and_rows(self):
    nrows = 10000
    random_values = np.random.random((nrows,4))
    random_values[:,1] *= 8
    random_values[:,2] *= 64
    random_values[:,3] *= 512

    buf = io.BytesIO()

    buf.write(b"\n\n# Comment row\n# Another comment row\n\n\n\n")
    for i in range(nrows): buf.write(b"%.15e\t%.15e\t%.15e\t%.15e\n" % tuple(random_values[i,:]))
    buf.write(b"\n\n# Comment row\n# Another comment row\n\n\n\n")

    # Now parse the random data. Interpret one of the columns as complex.
    buf.seek(0)
    parsed_vals = tdp.parse_tabular_data(buf.read(), dtypes=[float, float, complex, float])

    for col in [0,1,3]:
      self.assertTrue(np.abs(parsed_vals[f"col{col}"]/random_values[:,col] - 1).max() < 100*np.finfo(float).eps)

    self.assertTrue(np.abs(parsed_vals["col2"].real/random_values[:,2] - 1).max() < 100*np.finfo(float).eps)
    self.assertTrue(np.abs(parsed_vals["col2"].imag).max() < 100*np.finfo(float).eps)

  def test_full_tabular_data(self):

    # Test older data format versions too
    for version in [ "qcodes legacy",
                     "legacy variant 1",
                     "pre-v1",
                     "v1.0.0" ]:
      for newline in ["\n", "\r\n"]:

        tab_data = example_tabular_data(version, file_object=False, binary_mode=True, newline=newline)
        parsed_vals = tdp.parse_tabular_data(tab_data, dtypes=[float, complex, str, float] if version=="v1.0.0" else [float, float, float])

        self.assert_float_equality(parsed_vals["col0"][0], 5.900e9)
        self.assert_float_equality(parsed_vals["col0"][1], 5.905e9)
        self.assert_float_equality(parsed_vals["col0"][2], 5.910e9)
        self.assert_float_equality(parsed_vals["col0"][3], 5.915e9)
        self.assert_float_equality(parsed_vals["col0"][4], 5.920e9)

        last_col = "col3" if version=="v1.0.0" else "col2"
        self.assert_float_equality(parsed_vals[last_col][0], -8.724404509699187e-01)
        self.assert_float_equality(parsed_vals[last_col][1], -2.716625651538533e-01)
        self.assert_float_equality(parsed_vals[last_col][2], 4.430024269210494e-02)

        if version=="v1.0.0":
          self.assertEqual(len(parsed_vals.keys()), 4)
        else:
          self.assertEqual(len(parsed_vals.keys()), 3)
          self.assertEqual(len(parsed_vals["col0"]), 5)
          self.assertEqual(len(parsed_vals["col1"]), 5)
          self.assertEqual(len(parsed_vals["col2"]), 5)
  
  def test_long_footer(self):
    f = example_tabular_data("v1.0.0", file_object=False)
    
    # Add a long comment line to the footer
    footer_str = "#" + 10000 * " Very long comment" + "\n\n\n\n"
    f += footer_str

    f = io.BytesIO(bytes(f, "utf-8"))
 
    # parse the footer
    f.seek(0, io.SEEK_END)
    footer = PDataSingle._parse_footer(PDataSingle._extract_footer(f))

    self.assertEqual(footer["measurement_ended_at"], datetime.datetime(2023, 1, 22, 13, 7, 44, 551944))
    self.assertIsNone(np.testing.assert_array_equal(footer["snapshot_diffs_preceding_rows"], [0, 41, 82]))
    

