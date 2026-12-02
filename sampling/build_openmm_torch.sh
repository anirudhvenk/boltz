#!/usr/bin/env bash
set -euo pipefail

# Use the Python environment that runs Boltz. CUDA_HOME must point to a toolkit
# matching that environment's PyTorch CUDA version. Set CC/CXX if needed.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work="$root/.build"
python=$(command -v "${PYTHON:-python}")
python="$(cd -- "$(dirname -- "$python")" && pwd)/$(basename -- "$python")"
cuda=${CUDA_HOME:-/usr/local/cuda}
cc=$(command -v "${CC:-gcc}")
cxx=$(command -v "${CXX:-g++}")
openmm_version=8.6.1
swig_version=4.5.0
revision=b6532900ad825cb3d12193817a1e34a7f46ae6a3
source="$work/openmm-torch-$revision"
build="$work/openmm-torch-build"
packages="$work/packages"
tools="$work/tools"
openmm="$packages/OpenMM.libs"
swig="$tools/swig/data/bin/swig"

if [[ ! -x "$cuda/bin/nvcc" ]]; then
    echo "Set CUDA_HOME to the CUDA toolkit used by PyTorch." >&2
    exit 1
fi
torch=$("$python" -B -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
mkdir -p "$work/tmp" "$work/openmm-cache"
export TMPDIR="$work/tmp" PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME="$cuda" CC="$cc" CXX="$cxx"
export PATH="$cuda/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"

if [[ ! -f "$openmm/lib/plugins/libOpenMMCUDA.so" || ! -f "$packages/openmm/__init__.py" ]]; then
    "$python" -m pip install --target "$packages" --no-deps --upgrade \
        "OpenMM==$openmm_version" "OpenMM-CUDA-12==$openmm_version"
fi
if [[ ! -x "$swig" ]]; then
    "$python" -m pip install --target "$tools" --no-deps "swig==$swig_version"
fi
if [[ ! -f "$source/CMakeLists.txt" ]]; then
    archive="$work/openmm-torch.tar.gz"
    curl --fail --location --silent --show-error --output "$archive" \
        "https://codeload.github.com/openmm/openmm-torch/tar.gz/$revision"
    tar -xzf "$archive" -C "$work"
fi

export SWIG_LIB="$tools/swig/data/share/swig/$swig_version"
export LD_LIBRARY_PATH="$openmm/lib:$torch/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S "$source" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$cc" \
    -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_CUDA_HOST_COMPILER="$cxx" \
    -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
    -DCUDA_NVCC_EXECUTABLE="$cuda/bin/nvcc" \
    -DCUDA_TOOLKIT_ROOT_DIR="$cuda" \
    -DCUDAToolkit_ROOT="$cuda" \
    -DCUDA_TOOLKIT_INCLUDE="$cuda/include" \
    -DOPENMM_DIR="$openmm" \
    -DPYTORCH_DIR="$torch" \
    -DNN_BUILD_CUDA_LIB=ON \
    -DNN_BUILD_OPENCL_LIB=OFF \
    -DNN_BUILD_HIP_LIB=OFF \
    -DNN_BUILD_PYTHON_WRAPPERS=ON \
    -DPYTHON_EXECUTABLE="$python" \
    -DSWIG_EXECUTABLE="$swig"
cmake --build "$build" --target OpenMMTorch OpenMMTorchCUDA --parallel "${BUILD_JOBS:-2}"
cp "$build/libOpenMMTorch.so" "$openmm/lib/"
cp "$build/libOpenMMTorchCUDA.so" "$openmm/lib/plugins/"
PIP_TARGET="$packages" PIP_NO_DEPS=1 PIP_NO_BUILD_ISOLATION=1 PIP_UPGRADE=1 \
    cmake --build "$build" --target PythonInstall --parallel "${BUILD_JOBS:-2}"

{
    printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$packages"
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' \
        "$openmm/lib:$torch/lib:$cuda/lib64"
    printf 'export OPENMM_PLUGIN_DIR=%q\n' "$openmm/lib/plugins"
    printf 'export OPENMM_CACHE_DIR=%q\n' "$work/openmm-cache"
} > "$work/env.sh"
printf 'Load the bridge with source %q\n' "$work/env.sh"
