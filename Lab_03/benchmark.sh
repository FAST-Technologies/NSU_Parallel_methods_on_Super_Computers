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

BUILDS=(
    "float:build-float:f32:OFF"
    "double:build-double:f64:ON"
)

read -r -a BLOCKS <<< "${BLOCK_SIZES:-2 4 8 16 32}"
read -r -a EXTRA_CMAKE <<< "${CMAKE_ARGS:-}"

# ---------------------------------------------------------------------------
# Create a unique directory for this experiment batch.
# ---------------------------------------------------------------------------

RUN_TIMESTAMP="$(date -u +%Y%m%dT%H%M%S.%N)"
RUN_HASH="$(
    printf '%s|%s|%s|%s' \
        "$RUN_TIMESTAMP" \
        "$SCRIPT_DIR" \
        "${HOSTNAME:-unknown}" \
        "$$" \
        | sha256sum | cut -c1-10
)"

BATCH_ID="${RUN_TIMESTAMP}_${RUN_HASH}"
BATCH_DIR="$RESULTS_DIR/batch_$BATCH_ID"

SUMMARY="$BATCH_DIR/summary.csv"
FAILED_LIST="$BATCH_DIR/failed.txt"

mkdir -p "$BATCH_DIR"

echo "============================================================"
echo "CUDA Lab 03 benchmark"
echo "============================================================"
echo "Batch ID:       $BATCH_ID"
echo "Batch directory: $BATCH_DIR"
echo "Block sizes:    ${BLOCKS[*]}"
echo "Matrix sizes:   ${SIZES:-from executable configuration}"
echo "============================================================"

# ---------------------------------------------------------------------------
# Save experiment metadata.
# ---------------------------------------------------------------------------

{
    echo "Batch ID: $BATCH_ID"
    echo "UTC start: $RUN_TIMESTAMP"
    echo "Hostname: ${HOSTNAME:-unknown}"
    echo "Script directory: $SCRIPT_DIR"
    echo
    echo "Precision builds:"
    echo "  float: build-float, MATRIX_USE_DOUBLE=OFF"
    echo "  double: build-double, MATRIX_USE_DOUBLE=ON"
    echo
    echo "Matrix sizes: ${SIZES:-from executable --list-sizes}"
    echo "Block sizes: ${BLOCKS[*]}"
    echo "SKIP_BUILD: ${SKIP_BUILD:-0}"
    echo "CMAKE_ARGS: ${CMAKE_ARGS:-default}"
    echo
    echo "NUM_WARMUP and NUM_REPEATS:"
    echo "  See config.hpp in the source tree."
    echo
    echo "Git commit:"
    git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo "unavailable"
    echo
    echo "Git status:"
    git -C "$SCRIPT_DIR" status --short 2>/dev/null || true
    echo
    echo "Source file checksums:"
    for FILE in \
        benchmark.sh \
        config.hpp \
        main.cu \
        benchmark.cu \
        peak.cu \
        peak.hpp
    do
        if [[ -f "$SCRIPT_DIR/$FILE" ]]; then
            sha256sum "$SCRIPT_DIR/$FILE"
        fi
    done
} > "$BATCH_DIR/manifest.txt"

failures=0

# ---------------------------------------------------------------------------
# Run both precision configurations.
# ---------------------------------------------------------------------------

for BUILD in "${BUILDS[@]}"; do
    IFS=':' read -r PRECISION BUILD_DIR_NAME TAG USE_DOUBLE <<< "$BUILD"

    BUILD_DIR="$SCRIPT_DIR/$BUILD_DIR_NAME"
    EXECUTABLE="$BUILD_DIR/Lab_03"

    echo
    echo "============================================================"
    echo "Precision: $PRECISION"
    echo "Build directory: $BUILD_DIR"
    echo "============================================================"

    # Build.
    if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
        cmake \
            -S "$SCRIPT_DIR" \
            -B "$BUILD_DIR" \
            -DCMAKE_BUILD_TYPE=Release \
            -DMATRIX_USE_DOUBLE="$USE_DOUBLE" \
            "${EXTRA_CMAKE[@]}"

        cmake --build "$BUILD_DIR" --target Lab_03 --parallel
    else
        echo "Build skipped (SKIP_BUILD=1)"
    fi

    if [[ ! -x "$EXECUTABLE" ]]; then
        echo "ERROR: executable not found or not executable:"
        echo "  $EXECUTABLE"
        exit 1
    fi

    # Determine matrix sizes.
    if [[ -n "${SIZES:-}" ]]; then
        read -r -a MATRIX <<< "$SIZES"
    else
        LIST="$("$EXECUTABLE" --list-sizes)"
        mapfile -t MATRIX <<< "$LIST"
    fi

    OUT_DIR="$BATCH_DIR/$PRECISION"
    mkdir -p "$OUT_DIR"

    echo
    echo "Matrix sizes: ${MATRIX[*]}"
    echo "Block sizes:  ${BLOCKS[*]}"

    # -----------------------------------------------------------------------
    # Matrix-size and block-size sweep.
    # -----------------------------------------------------------------------

    for N in "${MATRIX[@]}"; do
        for BLOCK in "${BLOCKS[@]}"; do

            SOURCE="$BUILD_DIR/cuda_lab3_single_${TAG}_b${BLOCK}_N${N}.csv"
            NAME="cuda_lab3_${TAG}_N${N}_b${BLOCK}"
            DEST="$OUT_DIR/$NAME.csv"
            LOG="$OUT_DIR/$NAME.log"

            echo
            echo "------------------------------------------------------------"
            echo "Precision: $PRECISION | N=$N | Block=${BLOCK}x${BLOCK}"
            echo "------------------------------------------------------------"

            # Remove only stale files in the build directory.
            rm -f "$SOURCE"

            rc=0

            (
                cd "$BUILD_DIR"
                ./Lab_03 "$N" "$BLOCK"
            ) 2>&1 | tee "$LOG" || rc=$?

            # Preserve CSV output even if the executable returned an error.
            if [[ -s "$SOURCE" ]]; then
                mv -f "$SOURCE" "$DEST"

                # Create the combined summary with exactly one header.
                if [[ ! -f "$SUMMARY" ]]; then
                    head -n 1 "$DEST" > "$SUMMARY"
                fi

                tail -n +2 "$DEST" >> "$SUMMARY"
            elif [[ $rc -eq 0 ]]; then
                echo "ERROR: executable completed without producing CSV:"
                echo "  $SOURCE"
                rc=1
            fi

            if [[ $rc -ne 0 ]]; then
                echo "FAILED: $PRECISION N=$N block=$BLOCK exit_code=$rc"

                echo "$PRECISION N=$N block=$BLOCK exit_code=$rc" \
                    | tee -a "$FAILED_LIST" >&2

                failures=$((failures + 1))
            else
                echo "Completed: $PRECISION N=$N block=$BLOCK"
            fi

        done
    done
done

# ---------------------------------------------------------------------------
# Final report.
# ---------------------------------------------------------------------------

echo
echo "============================================================"
echo "Benchmark batch finished"
echo "============================================================"
echo "Batch ID:       $BATCH_ID"
echo "Batch directory: $BATCH_DIR"
echo "Summary CSV:    $SUMMARY"
echo "Failures:       $failures"

if [[ -f "$FAILED_LIST" ]]; then
    echo
    echo "Failed experiments:"
    cat "$FAILED_LIST"
fi

echo "============================================================"

if [[ $failures -ne 0 ]]; then
    exit 1
fi

exit 0