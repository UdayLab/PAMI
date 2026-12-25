#!/usr/bin/env bash
# Build PAMI, publish it on TestPyPI, test that release in a fresh virtual environment, then publish it on PyPI.
#
# Usage: ./uploadPYPI.sh            (from the root of the repository, on an up-to-date main)
#        ./uploadPYPI.sh --test-only (stop after the test of the TestPyPI release)
#
# The credentials come from ~/.pypirc (sections [testpypi] and [pypi]). Nothing outside a temporary folder is installed,
# uninstalled or deleted. A version that is already on PyPI cannot be uploaded again, so raise the version in setup.py
# first. The script stops at the first error.
set -euo pipefail

PYTHON=${PYTHON:-python3}
TEST_ONLY=0
[ "${1:-}" = "--test-only" ] && TEST_ONLY=1

cd "$(dirname "$0")"
VERSION=$($PYTHON -c "import re; print(re.search(r\"version='([^']+)'\", open('setup.py').read()).group(1))")
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
echo "PAMI $VERSION (temporary folder $WORK)"

if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    echo "The working tree has uncommitted changes; commit them or build from a clean checkout." >&2
    exit 1
fi

if $PYTHON - "$VERSION" <<'EOF'
import json, sys, urllib.request
try:
    releases = json.load(urllib.request.urlopen("https://pypi.org/pypi/pami/json", timeout=60))["releases"]
except Exception:
    sys.exit(1)
sys.exit(0 if sys.argv[1] in releases else 1)
EOF
then
    echo "Version $VERSION is already on PyPI; raise the version in setup.py." >&2
    exit 1
fi

echo "Setting up the build tools"
$PYTHON -m venv "$WORK/tools"
"$WORK/tools/bin/pip" install --quiet --upgrade pip build twine

echo "Building the source distribution and the wheel"
"$WORK/tools/bin/python" -m build --outdir "$WORK/dist" .
"$WORK/tools/bin/python" -m twine check "$WORK/dist/"*

echo "Uploading to TestPyPI"
"$WORK/tools/bin/python" -m twine upload --repository testpypi --non-interactive --disable-progress-bar "$WORK/dist/"*

echo "Installing PAMI $VERSION from TestPyPI into a fresh virtual environment"
$PYTHON -m venv "$WORK/test"
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if "$WORK/test/bin/pip" install --quiet --no-cache-dir --index-url https://test.pypi.org/simple/ \
        --extra-index-url https://pypi.org/simple/ "pami==$VERSION"; then
        break
    fi
    [ "$attempt" = 10 ] && { echo "PAMI $VERSION could not be installed from TestPyPI." >&2; exit 1; }
    echo "  not yet available on TestPyPI, retrying in 30 s"
    sleep 30
done

echo "Testing the installed release"
(
    cd "$WORK"
    "$WORK/test/bin/python" -c "import importlib.metadata as m, sys; v = m.version('pami'); print('installed', v); \
sys.exit(v != '$VERSION')"
    "$WORK/test/bin/python" -m PAMI.benchmark.check PAMI.frequentPattern.basic.FPGrowth.FPGrowth > "$WORK/check.log" 2>&1 \
        || { tail -20 "$WORK/check.log"; echo "The correctness check failed on the TestPyPI release." >&2; exit 1; }
    grep "pass" "$WORK/check.log" | tail -1
)

if [ "$TEST_ONLY" = 1 ]; then
    echo "Stopped after the test of the TestPyPI release (--test-only)."
    exit 0
fi

echo "Uploading PAMI $VERSION to PyPI"
"$WORK/tools/bin/python" -m twine upload --repository pypi --non-interactive --disable-progress-bar "$WORK/dist/"*

echo "Completed: https://pypi.org/project/pami/$VERSION/"
