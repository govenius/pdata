Contributing and licences
=========================

Contributions of all kinds are welcome, preferably as pull requests
through Github.


Core code
---------

Some principles that should help keep the system simple and
maintainable in the long term:

* Options should be explicit, rather than \*args or \*kwargs, when
  possible.
* We raise loud warnings (or exceptions) if we are not sure what the
  user wants.

Testing and linting
-------------------

pdata includes basic integration tests that verify high-level
functionality (see the test files in :file:`test/`). If it's easy,
please run them before submitting a pull request, to double check
that nothing accidentally broke::

  python -m pytest

This prints a one-line summary and only shows details for failures;
add ``-v`` to see each test as it runs.

If you're fixing a bug, it's a nice bonus to include a regression
test that fails without the fix.

Contributions adding automated tests of any kind are always welcome!

For linting, the project uses `ruff <https://docs.astral.sh/ruff/>`_.
If you'd like to check your changes locally::

  pip install ruff
  ruff check .

It's appreciated when everything it points out gets fixed, but
fixing just the lines you changed is enough.


Licenses
--------

pdata code is licensed under the MIT license (see :file:`LICENSE`),
with the following exceptions:

* :file:`pdata/static/style.css` and
  :file:`pdata/static/dataview-template.html` contain CSS and HTML
  from `xarray <https://docs.xarray.dev/en/stable/index.html>`_, which
  is licensed under Apache License Version 2.0 (see
  :file:`pdata/static/XARRAY_LICENSE`).
* xarray in turn uses :file:`pdata/static/icons-svg-inline.html`,
  which has IcoMoon icons licensed under CC BY 4.0 (see
  :file:`pdata/static/ICOMOON_LICENSE`).
