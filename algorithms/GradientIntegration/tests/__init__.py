
from pathlib import Path
import unittest


def require_local_diagnostics():
    """Diagnostic scripts/results are optional local artifacts, excluded from Git."""
    if not (Path(__file__).resolve().parents[1] / 'diagnostics').is_dir():
        raise unittest.SkipTest('Optional local diagnostics/ is not included in this checkout')
