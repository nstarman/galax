"""Operators on potentials. Private API.

See the public API in `galax.potential.ops`.
"""

__all__ = ["Stretch", "TidalExpansion", "ZStretch"]

from .stretch import Stretch, ZStretch
from .tidal import TidalExpansion
