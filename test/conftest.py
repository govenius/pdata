import sys

_orig_unraisablehook = sys.unraisablehook


def _quiet_shutdown_unraisablehook(args):
    exc = getattr(args, "exc_value", None) or getattr(args, "exception", None)
    err_msg = getattr(args, "err_msg", "") or ""
    # ipywidgets Widget.__del__ runs during interpreter shutdown and tries to
    # close its comm, which fails because Python is already tearing down
    # (sys.meta_path is None). Filter out that unraisable noise.
    if "meta_path" in err_msg:
        return
    if isinstance(exc, ImportError) and "meta_path" in str(exc):
        return
    _orig_unraisablehook(args)


sys.unraisablehook = _quiet_shutdown_unraisablehook
