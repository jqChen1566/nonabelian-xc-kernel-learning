#!/usr/bin/env bash
set -eo pipefail
: "${QE_SOURCE:?set QE_SOURCE to the Quantum ESPRESSO 7.6 source tree}"
: "${TOOLCHAIN_PREFIX:?set TOOLCHAIN_PREFIX to the toolchain install prefix}"
: "${LIBXC_ROOT:?set LIBXC_ROOT to the libxc 7.0.0 install prefix}"
: "${BUILD_DIR:=work/qe_libxc_build}"
: "${LOG_DIR:=work/logs}"
mkdir -p "$LOG_DIR"
rm -rf "$BUILD_DIR"
cmake -S "$QE_SOURCE" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$TOOLCHAIN_PREFIX/openmpi-5.0.8/bin/mpicc" \
  -DCMAKE_Fortran_COMPILER="$TOOLCHAIN_PREFIX/openmpi-5.0.8/bin/mpif90" \
  -DCMAKE_PREFIX_PATH="$TOOLCHAIN_PREFIX/fftw-3.3.10;$TOOLCHAIN_PREFIX/openblas-0.3.30;$TOOLCHAIN_PREFIX/scalapack-2.2.2" \
  -DBLAS_LIBRARIES="$TOOLCHAIN_PREFIX/openblas-0.3.30/lib/libopenblas.so" \
  -DLAPACK_LIBRARIES="$TOOLCHAIN_PREFIX/openblas-0.3.30/lib/libopenblas.so" \
  -DFFTW3_ROOT="$TOOLCHAIN_PREFIX/fftw-3.3.10" \
  -DFFTW3_DOUBLE="$TOOLCHAIN_PREFIX/fftw-3.3.10/lib/libfftw3.a" \
  -DFFTW3_DOUBLE_OPENMP="$TOOLCHAIN_PREFIX/fftw-3.3.10/lib/libfftw3_omp.a" \
  -DFFTW3_INCLUDE_DIRS="$TOOLCHAIN_PREFIX/fftw-3.3.10/include" \
  -DQE_ENABLE_LIBXC=ON \
  -DLIBXC_ROOT="$LIBXC_ROOT" \
  -DQE_ENABLE_MPI=ON -DQE_ENABLE_OPENMP=ON -DQE_ENABLE_SCALAPACK=ON \
  > "$LOG_DIR/qe_libxc_cmake.log" 2>&1
cmake --build "$BUILD_DIR" -j 64 --target pw \
  > "$LOG_DIR/qe_libxc_build.log" 2>&1
echo BUILD_DONE > "$LOG_DIR/qe_libxc_build.status"
