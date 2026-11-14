"""Weights used by both v2 hardware debug fixtures."""

# Neighboring inputs have different weights, with both signs on each rail.
PATTERN = (9, -6, 4, -8, 11, -3, 6, -12)
WEIGHTS = tuple(PATTERN[i:] + PATTERN[:i] for i in range(len(PATTERN)))
