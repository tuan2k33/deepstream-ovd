#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=${OVD_DS_HOME:-$HOME/.dev/deepstream}
D=$B/opt/nvidia/deepstream/deepstream-9.2
PY=$ROOT/.venv/bin/python
CUDA_VER=${CUDA_VER:-$(basename "$(readlink -f /usr/local/cuda)" | sed 's/cuda-//')}
SYS=/usr/lib/x86_64-linux-gnu
mkdir -p "$B/shim" "$B/build"

if [ ! -f "$D/lib/libnvds_infer.so.trt10" ] || [ ! -f "$B/build/pysm/pyservicemaker/_pydeepstream.so" ] || [ -n "${OVD_REBUILD:-}" ]; then

if [ ! -d "$D" ]; then
    curl -L -o "$B/ds.tbz2" https://github.com/NVIDIA/DeepStream/releases/download/v9.2.0/deepstream_sdk_v9.2.0_x86_64.tbz2
    tar xjf "$B/ds.tbz2" -C "$B" && rm "$B/ds.tbz2"
fi

ln -sf "$D/lib/libnvv4l2.so" "$B/shim/libv4l2.so.0"
ln -sf "$D/lib/libnvv4lconvert.so" "$B/shim/libv4lconvert.so.0"
for n in nvinfer nvinfer_plugin nvonnxparser; do ln -sf "$SYS/lib$n.so.11" "$B/shim/lib$n.so.10"; done

for lib in nvdsinfer_logger nvdsinfer; do
    rm -rf "$B/build/$lib" && cp -r "$D/sources/libs/$lib" "$B/build/$lib"
    sed -i "s|-I *\.\./\.\./\.\./includes|-I $D/sources/includes -I $D/includes|" "$B/build/$lib/Makefile"
done
python3 "$ROOT/setup/patch_nvdsinfer.py" "$B/build/nvdsinfer"
python3 "$ROOT/setup/patch_nvdsinfer_inputs.py" "$B/build/nvdsinfer"
for lib in nvdsinfer_logger nvdsinfer; do
    so=lib$(echo $lib | sed 's/nvdsinfer_logger/nvds_inferlogger/; s/^nvdsinfer$/nvds_infer/').so
    make -C "$B/build/$lib" CUDA_VER="$CUDA_VER" LIB_INSTALL_DIR="$D/lib/" -j4 > "$B/build/$lib.log" 2>&1 || { tail -20 "$B/build/$lib.log"; exit 1; }
    [ -f "$D/lib/$so.trt10" ] || cp "$D/lib/$so" "$D/lib/$so.trt10"
    cp "$B/build/$lib/$so" "$D/lib/$so"
done

"$PY" -m pip --version > /dev/null 2>&1 && "$PY" -m pip install -q pybind11 pyyaml || uv pip install -q --python "$PY" pybind11 pyyaml
rm -rf "$B/build/pysm" && cp -r "$D/service-maker/sources/python/src" "$B/build/pysm"
python3 "$ROOT/setup/patch_pyservicemaker.py" "$B/build/pysm"
mkdir -p "$B/build/dlpack/dlpack"
curl -sL -o "$B/build/dlpack/dlpack/dlpack.h" https://raw.githubusercontent.com/dmlc/dlpack/v1.0/include/dlpack/dlpack.h
pyc() { "$PY" -c "import sysconfig, pybind11; $1"; }
(cd "$B/build/pysm" && g++ -shared -fPIC -O2 -std=c++17 -DHAVE_CONFIG_H -DHAVE_X11 -Wno-deprecated-declarations -o pyservicemaker/_pydeepstream.so bindings/main.cpp \
    -Ibindings -Ibindings/docstrings -I"$(pyc 'print(pybind11.get_include())')" -I"$B/build/dlpack" -I"$(pyc 'print(sysconfig.get_paths()["include"])')" \
    $(pkg-config --cflags gstreamer-1.0) -I"$D/service-maker/includes" -I"$D/sources/includes" -I"$D/includes" \
    -L"$D/lib" -L"$(pyc 'print(sysconfig.get_config_var("LIBDIR"))')" -lnvds_service_maker -lnvds_service_maker_utils -lgstreamer-1.0 -lglib-2.0 -lgobject-2.0 \
    -lpython"$(pyc 'print(sysconfig.get_python_version())')" -Wl,-rpath,"$D/lib")
rm -f "$B/gst-registry.bin"
fi

g++ -shared -fPIC -O2 -std=c++17 -o "$ROOT/parser/libovd_parser.so" "$ROOT/parser/ovd_parser.cpp" -I"$D/includes" -I/usr/local/cuda/include

cd "$ROOT" && source setup/env.sh
grep -q NvDsInferUpdateInputLayers "$D/lib/libnvds_infer.so" || { echo "ERROR: $D/lib/libnvds_infer.so lacks the live text-input patch (patch_nvdsinfer_inputs.py): run OVD_REBUILD=1 bash setup/trt11.sh (run_text.py will not start without it)"; exit 1; }
ldd -r "$D/lib/libnvds_infer.so" "$D/lib/libnvds_nvmultiobjecttracker.so" | grep -E "not found|undefined" && exit 1
gst-inspect-1.0 nvinfer > /dev/null 2>&1
"$PY" -c "import pyservicemaker, tensorrt, sys; print('ok: pyservicemaker on Python', sys.version.split()[0], '+ TensorRT', tensorrt.__version__)"
