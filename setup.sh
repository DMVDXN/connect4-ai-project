#!/usr/bin/env bash
# One-step setup for macOS / Linux (also works in Git Bash on Windows).
#
# Run from the project folder:
#   bash setup.sh
#
# Creates a .venv virtual environment, installs requirements.txt, checks that
# the Connect Four environment loads, and runs the tests. Safe to run again.

set -euo pipefail
cd "$(dirname "$0")"

step() { printf '\n==> %s\n' "$1"; }
fail() { printf '\nSetup failed: %s\n' "$1" >&2; exit 1; }

# 1. Find Python 3.10+
step "Looking for Python 3.10 or newer"
PYTHON=""
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 &&
        "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done
[ -n "$PYTHON" ] || fail "Python 3.10+ not found. Install it from https://www.python.org/downloads/ and run this again."
"$PYTHON" --version

# 2. Create the virtual environment
if [ -x .venv/bin/python ]; then
    VENV_PY=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then
    VENV_PY=.venv/Scripts/python.exe
else
    VENV_PY=""
fi

if [ -n "$VENV_PY" ]; then
    step "Using existing .venv"
else
    step "Creating virtual environment in .venv"
    "$PYTHON" -m venv .venv || fail "could not create .venv (on Debian/Ubuntu: sudo apt install python3-venv)"
    if [ -x .venv/bin/python ]; then VENV_PY=.venv/bin/python; else VENV_PY=.venv/Scripts/python.exe; fi
fi

# 3. Install dependencies
step "Installing dependencies (this can take a few minutes the first time)"
"$VENV_PY" -m pip install --upgrade pip --quiet
"$VENV_PY" -m pip install -r requirements.txt || fail "pip install failed; see the error above"

# 4. Check the Connect Four environment
step "Checking that the Connect Four environment loads"
"$VENV_PY" -c "from environment import state_from_moves; s = state_from_moves([3, 3, 2]); print(s); print('Connect Four environment OK')" \
    || fail "Connect Four environment failed to load"
    
# 5. Run the tests
step "Running tests"
"$VENV_PY" -m pytest -q || fail "some tests failed; see the output above"

printf '\nSetup complete.\n'
if [ -x .venv/bin/python ]; then
    printf 'Activate the environment in each new terminal with:\n  source .venv/bin/activate\n'
else
    printf 'Activate the environment in each new terminal with:\n  source .venv/Scripts/activate\n'
fi
