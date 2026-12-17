#!/usr/bin/env bash
# Checks; CI runs this on every PR. Uses .venv when present.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
py="$(command -v python3)"
if [ -x "$root/.venv/bin/python" ]; then py="$root/.venv/bin/python"; fi
"$py" -m py_compile pipeline/*.py scripts/*.py
for f in docs/js/*.js worker/src/index.js; do node --check "$f"; done
"$py" pipeline/test_calibration.py
"$py" pipeline/test_validate.py
"$py" pipeline/validate.py docs/data
"$py" scripts/check_docs.py
