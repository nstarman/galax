"""`galax.potential.ops`: operators on potentials.

`TidalExpansion` takes a potential and returns another one. `Stretch` and
`ZStretch` are coordinate operators: they move points, and a
`galax.potential.TransformedPotential` or `galax.potential.TransformedDensity`
applies them to a potential or a density.
"""

__all__ = ["Stretch", "TidalExpansion", "ZStretch"]

from ._src.ops import Stretch, TidalExpansion, ZStretch
