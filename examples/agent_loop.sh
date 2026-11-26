#!/usr/bin/env bash
# Minimal stateless agent / shell loop using `python -m salbo ask / tell / status`.
# Replace the inline Python evaluator below with any compiler/GPU benchmark binary.
set -euo pipefail

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

cat > "$TMPDIR/space.json" <<'EOF'
{
  "tile_m": [32, 64, 128, 256],
  "tile_n": [32, 64, 128, 256],
  "unroll_k": [16, 32, 64],
  "swizzle": {"type": "choice", "choices": ["none", "xor"]}
}
EOF

LOG="$TMPDIR/run.jsonl"

for round in 1 2 3 4 5; do
    # 1. Ask SALBO for a batch of 4 candidates (JSON list on stdout).
    python3 -m salbo ask --space "$TMPDIR/space.json" --log "$LOG" -n 4 --maximize > "$TMPDIR/batch.json"

    # 2. Evaluate each candidate (plug your HIP compiler / runner here).
    python3 - "$TMPDIR/batch.json" "$TMPDIR/results.json" <<'PY'
import json, sys
cfgs = json.load(open(sys.argv[1]))
out = []
for c in cfgs:
    if c["tile_m"] * c["tile_n"] > 128 * 256:
        out.append({"config": c, "feasible": False, "reason": "vgpr_spill"})
    else:
        score = 100.0 - abs(c["tile_m"] - 128) * 0.2 - abs(c["tile_n"] - 128) * 0.2 + (8.0 if c["swizzle"] == "xor" else 0.0)
        out.append({"config": c, "score": score})
json.dump(out, open(sys.argv[2], "w"))
PY

    # 3. Record results back into the JSONL log.
    python3 -m salbo tell --space "$TMPDIR/space.json" --log "$LOG" --results "$TMPDIR/results.json" --maximize >/dev/null
done

# 4. Inspect best config, feasibility rate, and top knob importances.
python3 -m salbo status --space "$TMPDIR/space.json" --log "$LOG" --maximize
