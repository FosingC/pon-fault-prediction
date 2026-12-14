#!/usr/bin/env bash
# Run with bash. No activation, root privileges or changes to the base interpreter.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=${OM29_ROOT:-/mnt/data/pon-fault-prediction}
work="$root/workspace/full_network_reverse_relation_store_bundle"
out=${OM29_OUT:-"$work/run_om29_py311_v1"}
venv=${OM29_VENV:-"$HOME/.venvs/pon-om29-py311"}
python="$venv/bin/python"
marker="$venv/.pon-om29-v1"
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# The first three versions come from the August feature contract.
# Additional pins keep fresh installations and offline installs consistent.
packages=(
  numpy==2.4.6 pandas==3.0.5 scikit-learn==1.9.0
  scipy==1.17.1 joblib==1.6.0 threadpoolctl==3.7.0
  cloudpickle==3.1.2 narwhals==2.27.1 python-dateutil==2.9.0.post0 six==1.17.0
)

fail() { printf '[om29] %s\n' "$*" >&2; exit 1; }
is311() {
  "$1" -I -B -c 'import sys; sys.exit(sys.implementation.name != "cpython" or sys.version_info[:2] != (3,11))' 2>/dev/null
}
base_python() {
  local p
  if [[ -n "${OM29_PYTHON:-}" ]]; then
    is311 "$OM29_PYTHON" || fail "OM29_PYTHON must point to CPython 3.11."
    printf '%s\n' "$OM29_PYTHON"
    return
  fi
  for p in python3.11 python3 python /usr/bin/python3.11 /usr/local/bin/python3.11 /usr/local/pyenv/versions/3.11.*/bin/python3.11 "$HOME"/.pyenv/versions/3.11.*/bin/python3.11; do
    if is311 "$p"; then printf '%s\n' "$p"; return; fi
  done
  if command -v uv >/dev/null; then
    p=$(uv python find --no-project 3.11 2>/dev/null || true)
    if [[ -n "$p" ]] && is311 "$p"; then printf '%s\n' "$p"; return; fi
  fi
  fail "No CPython 3.11. Set OM29_PYTHON=/path/to/python3.11, or install Python 3.11 with venv. For diagnostics run: cat /etc/os-release; python3 -V; command -v uv conda pyenv"
}
check_env() {
  [[ -f "$marker" && -f "$venv/pyvenv.cfg" && -x "$python" ]] || fail "Run setup first. Expected $venv"
  "$python" -I -B - "$venv" "${packages[@]}" <<'PY'
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import sys
if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve() or sys.version_info[:2] != (3, 11):
    raise SystemExit("Expected the isolated OM29 Python 3.11 environment.")
for spec in sys.argv[2:]:
    name, expected = spec.split("==")
    try:
        current = version(name)
    except PackageNotFoundError:
        current = "missing"
    if current != expected:
        raise SystemExit(f"Expected {spec}, found {current}. Run setup again.")
import numpy, pandas, scipy, sklearn
print(f"[env] {sys.executable} Python={sys.version.split()[0]} numpy={numpy.__version__} pandas={pandas.__version__} sklearn={sklearn.__version__} scipy={scipy.__version__}")
PY
  if ! command -v lzop >/dev/null; then
    echo '[note] lzop unavailable. Smoke works. Reading compressed .lzo files for all requires lzop on PATH.'
  fi
}
setup_env() {
  local base
  set --
  [[ "$venv" == /* && ! -L "$venv" ]] || fail "Use a dedicated absolute OM29_VENV directory."
  if [[ -n "${OM29_WHEELS:-}" ]]; then
    [[ -d "$OM29_WHEELS" ]] || fail "OM29_WHEELS must be a directory of wheel files"
    set -- --no-index --find-links "$OM29_WHEELS"
  fi
  if [[ ! -e "$venv" ]]; then
    base=$(base_python)
    mkdir -p "$(dirname "$venv")"
    mkdir "$venv"
    printf 'pon-om29-py311-v1\n' > "$marker"
  fi
  [[ -f "$marker" && "$(cat "$marker")" == pon-om29-py311-v1 ]] || fail "Unmanaged environment at $venv. Set OM29_VENV to a new directory."
  if [[ ! -f "$venv/pyvenv.cfg" || ! -x "$python" ]]; then
    base=$(base_python)
    echo "[setup] $base -> $venv"
    "$base" -I -B -m venv "$venv"
  fi
  is311 "$python" || fail "The managed interpreter is unavailable or no longer Python 3.11. Choose a new OM29_VENV."
  "$python" -I -B -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)' || fail "Refusing to install into base Python."
  "$python" -I -B -m pip --version || "$python" -I -B -m ensurepip --upgrade
  "$python" -I -B -m pip install --no-user --only-binary=:all: "$@" "${packages[@]}"
  "$python" -I -B -m pip check
  check_env
  "$python" -B "$here/test_diagnostics.py" -v
  echo "[ready] OM29 environment verified"
}
case "${1:-}" in
  setup) setup_env ;;
  check) check_env ;;
  smoke|all)
    mode=$1
    shift
    check_env
    [[ -d "$work" ]] || fail "Missing $work. Check OM29_ROOT."
    if [[ "$mode" == smoke ]]; then set -- --raw-samples 0 "$@"; fi
    exec "$python" -u -B "$here/run_diagnostics.py" "$mode" --project-root "$root" --output "$out" "$@"
    ;;
  *) fail "Usage: bash om29.sh setup | check | smoke | all" ;;
esac
