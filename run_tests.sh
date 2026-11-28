#!/usr/bin/env bash
# Run every automated check: scheduler unit tests, then (if the three
# services are reachable) the end-to-end suites.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
BASE=${BASE:-http://127.0.0.1:8000}
status=0

echo "### scheduler unit tests"
"$PY" tests/test_scheduler.py || status=1

echo
echo "### scheduler end-to-end (isolated processes)"
"$PY" tests/test_scheduler_e2e.py || status=1

echo
if curl -sf "$BASE/health" >/dev/null 2>&1; then
  echo "### full drill smoke test against $BASE"
  "$PY" tests/smoke_test.py "$BASE" || status=1
else
  echo "### (skipped smoke_test.py: no services at $BASE; run ./start_local.sh)"
fi

exit $status
