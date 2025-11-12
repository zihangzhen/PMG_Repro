"""
PMG Combined - Personalized Movie Generation Combined Framework
This package combines inference models from pmg_cr with training infrastructure from pmg_pt.
"""

__version__ = "1.0.0"
__author__ = "PMG Team"

# Core modules
from . import datasets
from . import models
from . import modules
from . import utils

__all__ = [
    'datasets',
    'models',
    'modules',
    'utils'
]