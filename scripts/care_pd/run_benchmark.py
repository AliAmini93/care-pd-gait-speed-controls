#!/usr/bin/env python3
"""LOCO speed benchmark under the CARE-PD task convention: arms A0 (P1 replay) and A1 (grade 3 kept in training).

    python -I scripts/care_pd/run_benchmark.py --data-dir /path/to/care_pd --out-dir /path/to/results

Needs completed P0 and P1 results in --out-dir. The default runs both stages: fit (source-only models, label
firewall, mutation receipt, sealed predictions) and score (seal verified from disk, P1 reproduced, then the
metrics, once). See docs/benchmark_protocol.md.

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
    return L.run_tabular(("benchmark",), __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
