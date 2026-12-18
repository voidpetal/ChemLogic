"""Shared architecture-name normalisation.

``ArchitectureType.from_string`` expects the enum member names ("BARE", "CCE",
"CCD"), while configs and users typically write "bare".
"""

from __future__ import annotations

from chemlogic.utils.Pipeline import ArchitectureType

_ARCHITECTURES = {
    "bare": ArchitectureType.BARE,
    "cce": ArchitectureType.CCE,
    "ccd": ArchitectureType.CCD,
}


def normalize_architecture(value: str) -> ArchitectureType:
    """Map a config/CLI value to an ``ArchitectureType`` member."""
    key = value.strip().lower()
    try:
        return _ARCHITECTURES[key]
    except KeyError:
        raise ValueError(
            f"architecture must be one of: bare, CCE, CCD (got {value!r})"
        ) from None
