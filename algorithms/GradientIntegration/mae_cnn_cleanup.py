"""Compatibility import for the former Clean Up trainer module."""

import sys
from .trainers import mae as _trainer

sys.modules[__name__] = _trainer
