#!/usr/bin/env bash
set -euo pipefail

# PreCompact hook for Claude Code: seals the active transcript into a signed <8 KB PinDrop capsule.
STATE_DIR="${PINDROP_STATE_DIR:-$HOME/.local/share/pindrop/capsules}"
mkdir -p "$STATE_DIR"

TRANSCRIPT_PATH="${1:-}"
if [ -z "$TRANSCRIPT_PATH" ] && [ ! -t 0 ]; then
  HOOK_JSON="$(cat)"
  TRANSCRIPT_PATH="$(printf '%s' "$HOOK_JSON" | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for key in ("transcript_path", "transcriptPath", "path"):
    val = data.get(key)
    if isinstance(val, str) and val:
        print(val)
        break
')"
fi

if [ -z "$TRANSCRIPT_PATH" ] || [ ! -f "$TRANSCRIPT_PATH" ]; then
  echo "PinDrop PreCompact: no readable transcript path supplied; skipping seal." >&2
  exit 0
fi

HASH_ID="$(printf '%s' "$TRANSCRIPT_PATH" | python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.read().encode()).hexdigest()[:16])')"
OUT_FILE="$STATE_DIR/${HASH_ID}.pindrop.json"

if command -v pindrop >/dev/null 2>&1; then
  SEAL_OUT="$(pindrop seal "$TRANSCRIPT_PATH" --source-type transcript -o "$OUT_FILE" --json)"
else
  SEAL_OUT="$(python3 -m pindrop.cli seal "$TRANSCRIPT_PATH" --source-type transcript -o "$OUT_FILE" --json)"
fi

SUMMARY="$(printf '%s' "$SEAL_OUT" | python3 -c '
import json, os, sys
d = json.load(sys.stdin)
root = str(d.get("merkle_root", ""))[:16]
counts = d.get("counts", {})
out_path = sys.argv[1] if len(sys.argv) > 1 else ""
size = os.path.getsize(out_path) if out_path and os.path.isfile(out_path) else "?"
print(
    "sealed=%s t0=%s t1=%s poison=%s bytes=%s merkle=%s"
    % (
        counts.get("sealed_pins", 0),
        counts.get("t0", 0),
        counts.get("t1", 0),
        counts.get("poison", 0),
        size,
        root,
    )
)
' "$OUT_FILE")"

echo "PinDrop capsule sealed before compaction: ${OUT_FILE} (${SUMMARY}). After compaction, verify and recover dropped invariants with: pindrop verify \"${OUT_FILE}\" && pindrop recover \"${TRANSCRIPT_PATH}\" --capsule \"${OUT_FILE}\""
