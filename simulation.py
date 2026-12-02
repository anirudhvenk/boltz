"""Compatibility import for the relocated OpenMM sampler."""

import sys

from sampling import simulation

sys.modules[__name__] = simulation
