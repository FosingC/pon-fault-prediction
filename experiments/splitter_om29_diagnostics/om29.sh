#!/usr/bin/env bash
# Run with bash. No activation, root privileges or changes to the base interpreter.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=${OM29_ROOT:-/mnt/data/pon-fault-prediction}
work="$root/workspace/full_network_reverse_relation_store_bundle"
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
python_tag() {
  "$1" -I -B -c 'import sys
if sys.implementation.name != "cpython" or sys.version_info[:2] not in ((3,11), (3,12)):
    sys.exit(1)
print("py3" + str(sys.version_info.minor))' 2>/dev/null
}
base_python() {
  local p
  if [[ -n "${OM29_PYTHON:-}" ]]; then
    python_tag "$OM29_PYTHON" >/dev/null || fail "OM29_PYTHON must point to CPython 3.11 or 3.12."
    printf '%s\n' "$OM29_PYTHON"
    return
  fi
  for p in python3 python3.11 python3.12 python /usr/bin/python3.12 /usr/bin/python3.11 /usr/local/bin/python3.11 /usr/local/pyenv/versions/3.11.*/bin/python3.11 "$HOME"/.pyenv/versions/3.11.*/bin/python3.11; do
    if python_tag "$p" >/dev/null; then printf '%s\n' "$p"; return; fi
  done
  if command -v uv >/dev/null; then
    local version
    for version in 3.11 3.12; do
      p=$(uv python find --no-project "$version" 2>/dev/null || true)
      if [[ -n "$p" ]] && python_tag "$p" >/dev/null; then printf '%s\n' "$p"; return; fi
    done
  fi
  fail "No CPython 3.11 or 3.12. Set OM29_PYTHON to a supported interpreter with venv."
}
select_env() {
  local candidate existing=
  venv=${OM29_VENV:-}
  # Keep using an existing managed environment after logout or a PATH change.
  if [[ -z "$venv" && -z "${OM29_PYTHON:-}" ]]; then
    for candidate in "$HOME"/.venvs/pon-om29-py31{1,2}; do
      if [[ -f "$candidate/.pon-om29-v1" ]]; then
        [[ -z "$existing" ]] || fail "Two OM29 environments found. Set OM29_VENV to the one to use."
        existing=$candidate
      fi
    done
    venv=$existing
  fi
  if [[ -n "$venv" && -x "$venv/bin/python" && -f "$venv/.pon-om29-v1" ]]; then
    [[ "$venv" == /* && ! -L "$venv" ]] || fail "Use a dedicated absolute OM29_VENV directory."
    tag=$(python_tag "$venv/bin/python") || fail "Unsupported OM29 interpreter at $venv"
    if [[ -n "${OM29_PYTHON:-}" ]]; then
      [[ "$(python_tag "$OM29_PYTHON")" == "$tag" ]] || fail "OM29_PYTHON differs from OM29_VENV."
    fi
  else
    base=$(base_python)
    tag=$(python_tag "$base")
    venv=${venv:-"$HOME/.venvs/pon-om29-$tag"}
  fi
  [[ "$venv" == /* && ! -L "$venv" ]] || fail "Use a dedicated absolute OM29_VENV directory."
  if [[ "$venv" == "$HOME/.venvs/pon-om29-py311" || "$venv" == "$HOME/.venvs/pon-om29-py312" ]]; then
    [[ "$venv" == "$HOME/.venvs/pon-om29-$tag" ]] || fail "Version mismatch for $venv. Choose a new OM29_VENV."
  fi
  python="$venv/bin/python"
  marker="$venv/.pon-om29-v1"
  if [[ -e "$venv" ]]; then
    [[ -f "$marker" && "$(cat "$marker")" == "pon-om29-$tag-v1" ]] || fail "Unmanaged or mismatched environment at $venv. Set OM29_VENV to a new directory."
  fi
  out=${OM29_OUT:-"$work/run_om29_${tag}_v1"}
}
check_env() {
  [[ -f "$marker" && -f "$venv/pyvenv.cfg" && -x "$python" ]] || fail "Run setup first. Expected $venv"
  "$python" -I -B - "$venv" "$tag" "${packages[@]}" <<'PY'
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import sys
if (sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve()
        or sys.version_info[:2] not in ((3, 11), (3, 12)) or sys.argv[2] != f"py3{sys.version_info.minor}"):
    raise SystemExit("Expected the selected isolated OM29 Python 3.11 or 3.12 environment.")
for spec in sys.argv[3:]:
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
  set --
  if [[ -n "${OM29_WHEELS:-}" ]]; then
    [[ -d "$OM29_WHEELS" ]] || fail "OM29_WHEELS must be a directory of wheel files"
    set -- --no-index --find-links "$OM29_WHEELS"
  fi
  if [[ ! -e "$venv" ]]; then
    mkdir -p "$(dirname "$venv")"
    mkdir "$venv"
    printf 'pon-om29-%s-v1\n' "$tag" > "$marker"
  fi
  if [[ ! -f "$venv/pyvenv.cfg" || ! -x "$python" ]]; then
    base=${base:-$(base_python)}
    [[ "$(python_tag "$base")" == "$tag" ]] || fail "Cannot rebuild $venv with a different Python version."
    echo "[setup] $base -> $venv"
    "$base" -I -B -m venv "$venv" || fail "Python venv creation failed. Check the preceding error and run: python3 -m ensurepip --version"
  fi
  [[ "$(python_tag "$python")" == "$tag" ]] || fail "The managed interpreter differs from $tag. Choose a new OM29_VENV."
  "$python" -I -B -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)' || fail "Refusing to install into base Python."
  "$python" -I -B -m pip --version || "$python" -I -B -m ensurepip --upgrade
  "$python" -I -B -m pip install --no-user --only-binary=:all: "$@" "${packages[@]}"
  "$python" -I -B -m pip check
  check_env
  "$python" -B "$here/test_diagnostics.py" -v
  echo "[ready] OM29 environment verified"
}
case "${1:-}" in
  setup) select_env; setup_env ;;
  check) select_env; check_env ;;
  smoke|all)
    mode=$1
    shift
    select_env
    check_env
    [[ -d "$work" ]] || fail "Missing $work. Check OM29_ROOT."
    if [[ "$mode" == smoke ]]; then set -- --raw-samples 0 "$@"; fi
    exec "$python" -u -B "$here/run_diagnostics.py" "$mode" --project-root "$root" --output "$out" "$@"
    ;;
  *) fail "Usage: bash om29.sh setup | check | smoke | all" ;;
esac
