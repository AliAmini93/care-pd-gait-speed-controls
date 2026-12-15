#!/usr/bin/env python3
"""Four-grade ordinal searches on speed, each with nested source-only selection.

    python -I scripts/care_pd/run_ordinal.py search1 --data-dir /path/to/care_pd --out-dir /path/to/results

  search1          ordinal search I: 36 recipes, nine selectors; needs run_benchmark.py
  search2          ordinal search II: 36 recipes, seven selectors; independent of search I; needs run_benchmark.py
  multiobjective   three-grade (T3) and four-grade (T4) tasks, six objectives; needs run_benchmark.py and search1

The default runs fit and score. Oracle entries in the restricted results use held-out labels: they are capacity
diagnostics and cannot be deployed. See docs/ordinal_protocol.md.

Exit codes: 0 complete, 2 usage, 10 stage already completed, 20 an input, parity or fit check failed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extension_cli as L  # noqa: E402


def main(argv=None):
    return L.run_tabular(("search1", "search2", "multiobjective"), __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
