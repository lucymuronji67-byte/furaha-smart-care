"""otsupport - OT support-needs modelling and daily activity monitoring.

A dataset-agnostic pipeline: source data is mapped through a declarative
adapter into a canonical clinical schema, screened by a quality gate, then
used to fit per-site models. Nothing downstream of `adapter` ever references
a source column name.
"""

__version__ = "0.1.0"

CANONICAL_VERSION = "1.0"
