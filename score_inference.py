"""Compatibility import for the relocated force evaluator."""

import sys

from sampling import score_inference

sys.modules[__name__] = score_inference
