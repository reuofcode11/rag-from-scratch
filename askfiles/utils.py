"""Small helpers."""

import sys


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)
