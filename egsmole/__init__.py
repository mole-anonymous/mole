"""
EGSMOLE Library Initialization
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import key modules or functions here if needed
# Example:
# from .module_name import some_function
# from .utils import
from egsmole import dataset, model, module, trainer, utils

# from .trainer.trainer_molecule import Trainer

__all__ = ["utils", "dataset", "module", "model", "trainer"]
