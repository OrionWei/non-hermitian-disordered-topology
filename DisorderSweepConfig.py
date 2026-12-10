"""CODEX EDIT 2026-10-17: compatibility adapter; all densities live in parameters.py."""
import parameters
SETTINGS = parameters.SETTINGS
FAMILIES = parameters.FAMILIES
FAMILY_LABELS = parameters.FAMILY_LABELS
DISTRIBUTIONS = parameters.DISTRIBUTION_CANDIDATES

def case_names():
    return parameters.case_names()

def resolve_distribution(name):
    distribution = parameters.get_disorder_distribution(name)
    return (distribution.density, distribution.bounds, distribution.grid_size,
            distribution.metadata)
