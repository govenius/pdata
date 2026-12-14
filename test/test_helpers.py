
import unittest

import numpy as np

from pdata.helpers import NumpyJSONEncoder

class TestNumpyJSONEncoder(unittest.TestCase):
  """ Non-obvious branches of helpers.NumpyJSONEncoder. """

  def _enc(self, obj):
    import json
    return json.loads(json.dumps(obj, cls=NumpyJSONEncoder))

  def test_numpy_scalar(self):
    self.assertEqual(self._enc(np.int64(5)), 5)
    self.assertAlmostEqual(self._enc(np.float64(1.5)), 1.5)

  def test_ndarray(self):
    self.assertEqual(self._enc(np.array([1, 2, 3])), [1, 2, 3])

  def test_complex(self):
    self.assertEqual(self._enc(1.0 + 2.0j),
                     {"__dtype__": "complex", "re": 1.0, "im": 2.0})
    self.assertEqual(self._enc(np.complex128(1.0 + 2.0j)),
                     {"__dtype__": "complex", "re": 1.0, "im": 2.0})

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

