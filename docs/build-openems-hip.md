# Building openEMS with the HIP GPU backend (WSL, RX 9060 XT)

The openEMS install in `~/opt/openEMS` has no GPU backend: `--engine=gpu` fails with
"no GPU plugin". This build adds the HIP backend for AMD GPUs and installs into a
separate prefix, `~/opt/openEMS-hip`, so the CPU install stays untouched.

Measured on the M1 example layout (680k cells, stop at -40 dB): 94 s on the GPU against
about 9 min on 6 CPU threads, with S-parameters identical to the CPU engine (through
line: differences below 3e-7).

## Prerequisites

- ROCm 10.0 in WSL with the RX 9060 XT visible: `rocminfo` lists `gfx1200`.
- The HIP development files, which CMake needs to compile HIP code:

  ```
  sudo apt install amdrocm-runtime-dev10.0
  ```

  Without them CMake reports "Looking for a HIP compiler - NOTFOUND" and builds openEMS
  without the GPU backend, printing only a warning.

## Sources

Same versions as the CPU install (`openEMS --help` prints them):

```
mkdir -p ~/opt/openEMS-hip-src && cd ~/opt/openEMS-hip-src
git clone https://github.com/thliebig/fparser.git
git clone https://github.com/thliebig/CSXCAD.git && git -C CSXCAD checkout 7a24c756a
git clone https://github.com/thliebig/openEMS.git && git -C openEMS checkout ccb44721f
```

## Build

```
P=$HOME/opt/openEMS-hip

cmake -S fparser -B build-fparser -DCMAKE_INSTALL_PREFIX=$P -DCMAKE_BUILD_TYPE=Release
cmake --build build-fparser -j12 && cmake --install build-fparser

cmake -S CSXCAD -B build-csxcad -DCMAKE_INSTALL_PREFIX=$P -DFPARSER_ROOT_DIR=$P \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build-csxcad -j12 && cmake --install build-csxcad

HIPFLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15" \
cmake -S openEMS -B build-openems -DCMAKE_INSTALL_PREFIX=$P -DFPARSER_ROOT_DIR=$P \
      -DCSXCAD_ROOT_DIR=$P -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1200
cmake --build build-openems -j12 && cmake --install build-openems
```

The configure step must print `HIP GPU backend enabled, architectures: gfx1200`, and the
install must contain `~/opt/openEMS-hip/lib/openEMS/plugins/openEMS_gpu_hip_amd.so`.

**Why `HIPFLAGS`:** ROCm's clang picks the newest GCC folder, GCC 16, which has no C++
headers on this machine, so even CMake's test program fails ("'cstdlib' file not found").
The flag points clang at GCC 15, the system compiler. It has to go in the environment:
`-DCMAKE_HIP_FLAGS` does not reach CMake's compiler-detection step.

## Use

The Python bindings in `~/opt/openEMS/venv` are still linked to the CPU-only library.
`scripts/run_layout.py` therefore writes the model to XML and runs the HIP build's
executable on it, then post-processes with the bindings as usual:

```
~/opt/openEMS/venv/bin/python scripts/run_layout.py layouts/m1_example.json \
    --out runs/example_gpu --engine gpu --openems-bin ~/opt/openEMS-hip/bin/openEMS
```

The log names the backend: `Create FDTD engine (GPU, backend: HIP (AMD Radeon RX 9060 XT))`.
