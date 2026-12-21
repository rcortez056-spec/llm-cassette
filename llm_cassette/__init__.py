"""Record a model's replies once, then replay them in tests."""

from .cassette import (
    FORMAT,
    Cassette,
    CassetteError,
    CassetteExhausted,
    CassetteFormatError,
    CassetteMismatch,
    CassetteUnused,
    RecordedModelError,
    describe_difference,
    load,
)

__version__ = "0.1.0"

__all__ = [
    "FORMAT",
    "Cassette",
    "CassetteError",
    "CassetteExhausted",
    "CassetteFormatError",
    "CassetteMismatch",
    "CassetteUnused",
    "RecordedModelError",
    "describe_difference",
    "load",
]
