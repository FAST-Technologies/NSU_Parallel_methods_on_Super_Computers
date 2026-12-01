#!/usr/bin/env bash
#
# Builds float and double versions and runs every combination
# (precision x matrix size x block size). Each combination gets its own CSV.
#
# Usage:      ./benchmark.sh
# Overrides:  SIZES="256 512" BLOCK_SIZES="16 32" ./benchmark.sh
#             SKIP_BUILD=1 ./benchmark.sh
#             CMAKE_ARGS="-DLAB_CUDA_ARCHS=89" ./benchmark.sh
#
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="$SCRIPT_DIR/results"
SUMMARY="$RESULTS_DIR/summary.csv"
FAILED_LIST="$RESULTS_DIR/failed.txt"

# name : build directory : tag : MATRIX_USE_DOUBLE
BUILDS=(
    "float:build-float:f32:OFF"
    "double:build-double:f64:ON"
)

read -r -a BLOCKS <<< "${BLOCK_SIZES:-2 4 8 16 32}"
read -r -a EXTRA_CMAKE <<< "${CMAKE_ARGS:-}"

mkdir -p "$RESULTS_DIR"
rm -f "$SUMMARY" "$FAILED_LIST"
failures=0

for BUILD in "${BUILDS[@]}"; do
    IFS=':' read -r PRECISION BUILD_DIR_NAME TAG USE_DOUBLE <<< "$BUILD"
    BUILD_DIR="$SCRIPT_DIR/$BUILD_DIR_NAME"
    EXECUTABLE="$BUILD_DIR/Lab_03"

    if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
        echo "=== Building $PRECISION ==="
        cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
              -DMATRIX_USE_DOUBLE="$USE_DOUBLE" ${EXTRA_CMAKE[@]+"${EXTRA_CMAKE[@]}"}
        cmake --build "$BUILD_DIR" --target Lab_03 --parallel
    fi

    if [[ ! -x "$EXECUTABLE" ]]; then
        echo "Error: executable not found: $EXECUTABLE" >&2
        exit 1
    fi

    # Matrix sizes come from config.hpp unless SIZES is set.
    if [[ -n "${SIZES:-}" ]]; then
        read -r -a MATRIX <<< "$SIZES"
    else
        LIST="$("$EXECUTABLE" --list-sizes)"
        mapfile -t MATRIX <<< "$LIST"
    fi

    OUT_DIR="$RESULTS_DIR/$PRECISION"
    mkdir -p "$OUT_DIR"

    for N in "${MATRIX[@]}"; do
        for BLOCK in "${BLOCKS[@]}"; do
            SOURCE="$BUILD_DIR/cuda_lab3_single_${TAG}_b${BLOCK}_N${N}.csv"
            NAME="cuda_lab3_${TAG}_N${N}_b${BLOCK}"
            DEST="$OUT_DIR/$NAME.csv"

            echo
            echo "=== $PRECISION | N=$N | block ${BLOCK}x${BLOCK} ==="
            rm -f "$SOURCE" "$DEST"

            rc=0
            (cd "$BUILD_DIR" && ./Lab_03 "$N" "$BLOCK") 2>&1 \
                | tee "$OUT_DIR/$NAME.log" || rc=$?

            # Keep partial results even if the program failed.
            if [[ -s "$SOURCE" ]]; then
                mv -f "$SOURCE" "$DEST"
                [[ -f "$SUMMARY" ]] || head -n 1 "$DEST" > "$SUMMARY"
                tail -n +2 "$DEST" >> "$SUMMARY"
                echo "Saved: $DEST"
            elif [[ $rc -eq 0 ]]; then
                rc=1
            fi

            if [[ $rc -ne 0 ]]; then
                echo "$PRECISION N=$N block=$BLOCK exit_code=$rc" | tee -a "$FAILED_LIST" >&2
                failures=$((failures + 1))
            fi
        done
    done
done

echo
echo "Results directory: $RESULTS_DIR"
echo "Combined table:    $SUMMARY"
if [[ $failures -ne 0 ]]; then
    echo "Combinations with errors: $failures (see $FAILED_LIST)" >&2
    exit 2
fi
echo "All benchmarks completed successfully."