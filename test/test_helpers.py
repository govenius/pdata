
import unittest

import numpy as np

from pdata.helpers import NumpyJSONEncoder, get_keys, get_subdict, preprocess_snapshot


class TestNumpyJSONEncoder(unittest.TestCase):
  """ Non-obvious branches of helpers.NumpyJSONEncoder. """

  def _enc(self, obj):
    import json
    return json.loads(json.dumps(obj, cls=NumpyJSONEncoder))

  def test_numpy_scalar(self):
    for value, expected in [(np.int64(5), 5), (np.float64(1.5), 1.5)]:
      with self.subTest(value=value):
        self.assertEqual(self._enc(value), expected)

  def test_ndarray(self):
    for arr, expected in [
      (np.array([1, 2, 3]), [1, 2, 3]),
      (np.array([[1.0, 2.0], [3.0, 4.0]]), [[1.0, 2.0], [3.0, 4.0]]),
    ]:
      with self.subTest(arr=arr):
        self.assertEqual(self._enc(arr), expected)

  def test_complex(self):
    expected = {"__dtype__": "complex", "re": 1.0, "im": 2.0}
    for value in [1.0 + 2.0j, np.complex128(1.0 + 2.0j)]:
      with self.subTest(value=value):
        self.assertEqual(self._enc(value), expected)

  def test_ufloat(self):
    import uncertainties
    self.assertEqual(self._enc(uncertainties.ufloat(1.0, 0.1)),
                     {"__dtype__": "UFloat", "nominal_value": 1.0, "std_dev": 0.1})

  def test_jsonencoder_method(self):
    class WithEncoder:
      def _JSONEncoder(self): return {"custom": "value"}
    self.assertEqual(self._enc(WithEncoder()), {"custom": "value"})

  def test_pickle_protocol(self):
    class Point:
      def __init__(self, x, y): self.x, self.y = x, y
      def __getnewargs__(self): return (self.x, self.y)
    self.assertEqual(self._enc(Point(1, 2)),
                     {"__class__": "Point", "__args__": [1, 2]})

  def test_userdict(self):
    import collections
    self.assertEqual(self._enc(collections.UserDict({"a": 1, "b": 2})),
                     {"a": 1, "b": 2})

  def test_str_fallback(self):
    class Opaque: pass
    obj = Opaque()
    self.assertEqual(self._enc(obj), str(obj))


class TestGetKeys(unittest.TestCase):
  """ helpers.get_keys(): dict-like keys, list-like indices, rejections. """

  def test_dict_returns_keys(self):
    self.assertEqual(get_keys({"a": 1, "b": 2}), ["a", "b"])

  def test_list_returns_indices(self):
    self.assertEqual(get_keys([10, 20, 30]), [0, 1, 2])

  def test_tuple_returns_indices(self):
    self.assertEqual(get_keys((1, 2)), [0, 1])

  def test_empty_list(self):
    self.assertEqual(get_keys([]), [])

  def test_rejects_str_by_default(self):
    with self.assertRaises(TypeError):
      get_keys("abc")

  def test_accepts_str_when_not_rejected(self):
    self.assertEqual(get_keys("abc", reject_str=False), [0, 1, 2])

  def test_rejects_ndarray(self):
    # ndarray is not a Mapping/Sequence, so it is rejected by the
    # isinstance guard up front, regardless of reject_ndarray.
    with self.assertRaises(TypeError):
      get_keys(np.array([1, 2, 3]))
    with self.assertRaises(TypeError):
      get_keys(np.array([1, 2, 3]), reject_ndarray=False)

  def test_rejects_non_container(self):
    with self.assertRaises(TypeError):
      get_keys(42)


class TestGetSubdict(unittest.TestCase):
  """ helpers.get_subdict(): walk a nested structure down to a leaf. """

  def test_nested_dict(self):
    self.assertEqual(get_subdict({"a": {"b": {"c": 5}}}, ["a", "b", "c"]), 5)

  def test_intermediate_leaf(self):
    self.assertEqual(get_subdict({"a": 1}, ["a"]), 1)

  def test_empty_keys_returns_whole(self):
    d = {"a": 1}
    self.assertIs(get_subdict(d, []), d)


class TestPreprocessSnapshot(unittest.TestCase):
  """ helpers.preprocess_snapshot(): ts deletion and ndarray conversion. """

  def test_deletes_timestamps_by_default(self):
    snap = {"a": {"ts": "2026-01-01T00:00:00", "x": 1}}
    preprocess_snapshot(snap)
    self.assertNotIn("ts", snap["a"])
    self.assertEqual(snap["a"]["x"], 1)

  def test_keeps_timestamps_when_disabled(self):
    snap = {"a": {"ts": "2026-01-01T00:00:00"}}
    preprocess_snapshot(snap, delete_timestamps=False)
    self.assertIn("ts", snap["a"])

  def test_ndarray_kept_by_default(self):
    arr = np.array([1, 2, 3])
    snap = {"a": arr}
    preprocess_snapshot(snap)
    self.assertIs(snap["a"], arr)  # left untouched, still an ndarray

  def test_ndarray_converted_when_requested(self):
    snap = {"a": np.array([1, 2, 3])}
    preprocess_snapshot(snap, convert_ndarrays=True)
    self.assertIsInstance(snap["a"], list)
    self.assertEqual(snap["a"], [1, 2, 3])

  def test_nested_ndarray_converted(self):
    snap = {"a": {"b": np.array([4, 5])}}
    preprocess_snapshot(snap, convert_ndarrays=True)
    self.assertEqual(snap["a"]["b"], [4, 5])

  def test_ndarray_inside_list_converted(self):
    snap = {"a": [np.array([1]), {"ts": "t", "b": 2}]}
    preprocess_snapshot(snap, convert_ndarrays=True)
    self.assertEqual(snap["a"][0], [1])
    self.assertNotIn("ts", snap["a"][1])

  def test_returns_same_object(self):
    snap = {"a": 1}
    self.assertIs(preprocess_snapshot(snap), snap)

