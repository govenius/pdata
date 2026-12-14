
import unittest
from unittest import mock

import pdata.jupyter_helpers as jh


class TestJupyterHelpers(unittest.TestCase):
  """ The jupyter_helpers functions, called from outside a Jupyter
     session (and with a mocked Jupyter session). """

  def test_in_jupyterlab_outside_notebook(self):
    # No Jupyter server running --> not in JupyterLab
    self.assertFalse(jh.in_jupyterlab())

  def test_get_notebook_name_outside_notebook(self):
    # No kernel connection file --> no notebook name
    self.assertIsNone(jh.get_notebook_name())

  def test_save_notebook_lab(self):
    # In JupyterLab: the frontend docmanager save command is executed
    with mock.patch.object(jh.time, "sleep"):
      with mock.patch("ipylab.JupyterFrontEnd") as jfe, \
           mock.patch.object(jh, "in_jupyterlab", return_value=True):
        jh.save_notebook()

    jfe.assert_called_once()
    jfe.return_value.commands.execute.assert_called_once_with("docmanager:save")

  def test_save_notebook_classic_notebook(self):
    # Not in JupyterLab: fall back to the classic Notebook
    # save_checkpoint JavaScript
    with mock.patch.object(jh.time, "sleep"):
      with mock.patch("ipylab.JupyterFrontEnd", side_effect=ImportError), \
           mock.patch.object(jh, "in_jupyterlab", return_value=False):
        jh.save_notebook()
