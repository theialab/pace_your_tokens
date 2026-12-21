#!/usr/bin/env bash
# Installs everything but the datasets, into the active conda environment:
#
#   1. the Python dependencies at their tested versions (requirements.txt) and this package;
#   2. habitat-sim 0.3.3 and magnum, from the prebuilt wheels or built with build_habitat_wheel.sh;
#   3. the IPA Voronoi segmentation library, into $PACEDNAV_DATA_ROOT/native/;
#   4. the MSGNav and 3D-Mem sources, patched, and the detector/baseline Docker image;
#   5. the dashboard's Node packages.
#
# Run it from anywhere, after `conda activate pacednav`:
#
#   scripts/setup.sh
#
# Steps 4 and 5 are skipped, with a note at the end, when Docker or npm is not installed.
# OPENCV_ROOT names an extracted Linux OpenCV installation when pkg-config has no opencv4.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
skipped=()

step() { printf '\n==> %s\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ -n "${CONDA_PREFIX:-}" ] || fail "activate the conda environment first: conda activate pacednav"
python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' \
    || fail "the environment's python must be 3.11 (see the README)"

step "Python dependencies"
pip install -r requirements.txt

step "habitat-sim and magnum"
habitat="$(ls habitat_sim-0.3.3-*.whl dist/habitat_sim-0.3.3-*.whl 2>/dev/null | head -n 1 || true)"
if [ -z "$habitat" ]; then
    echo "no habitat-sim wheel in the repository root or dist/: building one (this takes a while)"
    scripts/build_habitat_wheel.sh
    habitat="$(ls dist/habitat_sim-0.3.3-*.whl | head -n 1)"
fi
magnum="$(ls "$(dirname "$habitat")"/magnum-*.whl | head -n 1)"
pip install "$habitat" "$magnum"
pip install -e ".[live,dev]"
python -c 'import habitat_sim, magnum; print("habitat-sim", habitat_sim.__version__)'

step "Segmentation library (IPA Voronoi)"
if [ -n "${OPENCV_ROOT:-}" ]; then
    python scripts/build_ipa_voronoi.py --opencv-root "$OPENCV_ROOT"
else
    pkg-config --exists opencv4 \
        || fail "OpenCV development files not found: install them (e.g. libopencv-dev) or set OPENCV_ROOT"
    python scripts/build_ipa_voronoi.py
fi

step "Baselines and detector image"
python scripts/setup_baselines.py
if command -v docker >/dev/null; then
    docker build -t pacednav/msgnav baselines/msgnav
else
    skipped+=("the Docker image pacednav/msgnav (install Docker, then rerun)")
fi

step "Dashboard"
if command -v npm >/dev/null; then
    npm ci --prefix frontend
    [ -e frontend/.env.local ] || cp frontend/.env.example frontend/.env.local
else
    skipped+=("the dashboard's Node packages (install Node 20.9 or later, then rerun)")
fi

printf '\nSetup done.\n'
for one in "${skipped[@]}"; do
    printf 'skipped: %s\n' "$one"
done
