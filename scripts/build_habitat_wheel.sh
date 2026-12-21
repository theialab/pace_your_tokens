#!/usr/bin/env bash
# Builds habitat-sim v0.3.3 (headless, no Bullet) and its magnum python bindings as relocatable
# manylinux wheels in dist/. Needs micromamba, mamba or conda on PATH; every other build tool
# comes from conda-forge into a throwaway env under $WORK, so no root access is needed.
#
#   scripts/build_habitat_wheel.sh            # wheels in dist/
#   WORK=/big/disk/habitat scripts/build_habitat_wheel.sh
#
# The GPU driver libraries (libEGL, libGL, libGLX, libOpenGL, libGLdispatch) are not bundled;
# they come from the host.
set -euo pipefail

TAG=v0.3.3
PYTHON=3.11
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$ROOT/build/habitat}"
DIST="${DIST:-$ROOT/dist}"
ENV="$WORK/env"
SRC="$WORK/habitat-sim"
RAW="$WORK/raw"

for tool in micromamba mamba conda; do
    if command -v "$tool" >/dev/null; then CONDA="$tool"; break; fi
done
[ -n "${CONDA:-}" ] || { echo "micromamba, mamba or conda is required on PATH" >&2; exit 1; }

mkdir -p "$WORK" "$DIST" "$RAW"
export TMPDIR="${TMPDIR:-$WORK/tmp}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WORK/pip-cache}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

if [ ! -d "$ENV" ]; then
    "$CONDA" create -y -p "$ENV" -c conda-forge --override-channels \
        "python=$PYTHON" cmake ninja "gxx_linux-64=12" "gcc_linux-64=12" "sysroot_linux-64=2.28" git make pkg-config patchelf \
        auditwheel pip "setuptools<81" wheel zlib \
        libegl-devel libgl-devel libglvnd-devel libglx-devel
fi

if [ ! -d "$SRC" ]; then
    git clone --depth 1 --branch "$TAG" --recurse-submodules --shallow-submodules -j8 \
        https://github.com/facebookresearch/habitat-sim "$SRC"
fi

# Everything below runs inside the build env, so the conda compilers are activated.
"$CONDA" run -p "$ENV" env SRC="$SRC" RAW="$RAW" DIST="$DIST" bash -euo pipefail -c '
    export HEADLESS=True WITH_BULLET=OFF CMAKE_ARGS="-DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DOpenGL_GL_PREFERENCE=LEGACY"
    export CMAKE_POLICY_VERSION_MINIMUM=3.5          # reaches the sub-builds that CMAKE_ARGS does not
    export CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)"
    # The conda sysroot has glibc 2.28 headers, so the wheels need glibc 2.28 or newer. The C++
    # runtime stays dynamic: the conda environment these wheels install into supplies it, and a
    # second, static copy next to the one PyTorch loads corrupts the heap.
    export CXXFLAGS="${CXXFLAGS:-} -include cstdint"   # assimp 5.x lacks the include newer GCC needs
    cd "$SRC"
    rm -rf build "$RAW"/*.whl
    python setup.py bdist_wheel --skip-install-magnum -d "$RAW"
    bindings="$(find build -type d -path "*deps/magnum-bindings/src/python" | head -n 1)"
    pip wheel --no-deps --no-build-isolation "$bindings" -w "$RAW"

    # Relocatable wheels: strip debug info, drop the build tree from the rpaths, then let
    # auditwheel copy in any library that is not part of the manylinux base set. The
    # libraries that talk to the GPU driver stay out.
    mkdir -p "$RAW/clean"
    rm -rf "$RAW/clean"/* "$DIST"/*.whl
    for wheel in "$RAW"/*.whl; do
        unpacked="$(mktemp -d -p "$RAW")"
        python -m wheel unpack "$wheel" -d "$unpacked"
        find "$unpacked" -name "*.so*" -type f -exec "${STRIP:-strip}" --strip-debug {} +
        find "$unpacked" -name "*.so*" -exec patchelf --remove-rpath {} +
        python -m wheel pack "$unpacked"/* -d "$RAW/clean"
        rm -rf "$unpacked"
    done
    for wheel in "$RAW"/clean/*.whl; do
        auditwheel repair "$wheel" -w "$DIST" \
            --exclude libEGL.so.1 --exclude libGL.so.1 --exclude libGLX.so.0 \
            --exclude libOpenGL.so.0 --exclude libGLdispatch.so.0
    done
'
ls -l "$DIST"
