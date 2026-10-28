"""
Amendment generators - one per amendment type.

Each generator handles:
1. Determining item constraints from template
2. Generating the amendment data
3. Computing edit_params for edit_executor
4. Filling template placeholders
5. Resolving actual dimensions
"""

from .base import BaseAmendmentGenerator
from .delete import DeleteGenerator
from .add_new import AddNewGenerator
from .add_existing_same_size import AddExistingSameSizeGenerator
from .add_existing_different_size import AddExistingDifferentSizeGenerator
from .substitute import SubstituteGenerator
from .modify_size import ModifySizeGenerator
from .modify_ingredients import ModifyIngredientsGenerator

__all__ = [
    'BaseAmendmentGenerator',
    'DeleteGenerator',
    'AddNewGenerator',
    'AddExistingSameSizeGenerator',
    'AddExistingDifferentSizeGenerator',
    'SubstituteGenerator',
    'ModifySizeGenerator',
    'ModifyIngredientsGenerator',
]

