#!/usr/bin/env python3
"""Tiny stand-in for any compiled benchmark binary (replace with your own executable)."""

import argparse
import sys

p = argparse.ArgumentParser()
p.add_argument("--tm", type=int, required=True)
p.add_argument("--tn", type=int, required=True)
p.add_argument("--uk", type=int, required=True)
p.add_argument("--sw", required=True)
a = p.parse_args()

if a.tm * a.tn > 128 * 256:
    sys.exit(3)  # register_spill

score = 120.0 - 0.25 * abs(a.tm - 128) - 0.25 * abs(a.tn - 128)
score *= 1.10 if a.uk == 32 else 0.94
score *= 1.08 if a.sw == "xor" else 0.96
print(f"kernel_avg: {score:.2f} GFLOPS")
