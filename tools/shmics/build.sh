#!/bin/bash
# Build this repository with the SHMICS variant, in a fresh clone or again:
#   tools/shmics/build.sh [shmics_reflectance.bin]
# JOBS=8            compile jobs
# PYTHON=python3    interpreter for build-venv
# ARCH=-march=...   CPU to compile for. Default: this one. On a cluster whose
#                   nodes differ use e.g. ARCH=-march=x86-64-v3
# The optional file is the table of measured reflectances, which is not in git
# because part of the measurements is for academic use only.
set -euo pipefail
cd "$(dirname "$0")/../.."
git submodule update --init --recursive

# Changes to a submodule that is not ours: tighter CUDA allocations
patch=$PWD/tools/shmics/drjit-core.patch core=ext/drjit/ext/drjit-core
if git -C $core apply --reverse --check "$patch" 2> /dev/null; then echo "drjit-core: already patched"
else git -C $core apply "$patch"; echo "drjit-core: patched"; fi

if ! build-venv/bin/python -c "import nanobind_backend, numpy, scipy, OpenEXR, PIL, ninja" 2> /dev/null; then
  # Debian and Ubuntu split pip out of venv (python3-venv). Without it, get pip from its authors
  if ! build-venv/bin/python -m pip --version > /dev/null 2>&1; then
    "${PYTHON:-python3}" -m venv --clear build-venv > /dev/null 2>&1 || {
      "${PYTHON:-python3}" -m venv --clear --without-pip build-venv
      curl -fsSL https://bootstrap.pypa.io/get-pip.py -o build-venv/get-pip.py
      build-venv/bin/python build-venv/get-pip.py -q; }
  fi
  build-venv/bin/python -m pip install -q ninja nanobind-backend numpy scipy OpenEXR Pillow
fi
export PATH=$PWD/build-venv/bin:$PATH
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/build-venv/bin/python" \
  -DMI_DEFAULT_VARIANTS=scalar_rgb,cuda_ad_rgb,cuda_spectral31 \
  ${ARCH:+-DMI_NATIVE_FLAGS="$ARCH"}
ninja -C build -j "${JOBS:-8}"
[ $# -eq 0 ] || cp "$1" build/data/shmics_reflectance.bin
[ -f build/data/shmics_reflectance.bin ] || echo "Still missing: build/data/shmics_reflectance.bin"
PYTHONPATH=build/python build-venv/bin/python -c 'import mitsuba as mi; print("Mitsuba", mi.__version__, mi.variants())'
