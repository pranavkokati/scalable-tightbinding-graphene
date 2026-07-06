"""
stbg: Scalable Tight-Binding Graphene
=====================================

A reference implementation of the band-structure scaling relations and
quantum-transport calculations of

    M.-H. Liu, P. Rickhaus, P. Makk, E. Tovari, R. Maurand, F. Tkatschenko,
    M. Weiss, C. Schoenenberger, and K. Richter,
    "Scalable Tight-Binding Model for Graphene",
    Phys. Rev. Lett. 114, 036601 (2015). DOI: 10.1103/PhysRevLett.114.036601

See the top-level README.md for the physics background, what is and is not
faithfully reproduced, and how to run each figure script.
"""

from . import constants  # noqa: F401
from . import scaling  # noqa: F401

__all__ = ["constants", "scaling"]
__version__ = "0.1.0"
