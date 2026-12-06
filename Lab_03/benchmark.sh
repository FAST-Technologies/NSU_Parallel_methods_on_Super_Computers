#!/usr/bin/env bash
#
# Builds float and double versions for every block size and runs
# every combination (precision x matrix size x block size).
# Each precision/block-size pair has its own build directory.
# Each matrix-size/block-size combination gets its own CSV and log.
#
# Usage:
#   ./benchmark.sh
#
# Overrides:
#   SIZES="256 512" BLOCK_SIZES="16 32" ./benchmark.sh
#   SKIP_BUILD=1 ./benchmark.sh
#   CMAKE_ARGS="-DLAB_CUDA_ARCHS=89" ./benchmark.sh
#

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="$SCRIPT_DIR/results"

BUILDS=(
    "float:f32:OFF"
    "double:f64:ON"
)

read -r -a BLOCKS <<< "${BLOCK_SIZES:-2 4 8 16 32}"
read -r -a EXTRA_CMAKE <<< "${CMAKE_ARGS:-}"

# ---------------------------------------------------------------------------
# Validate input parameters.
# ---------------------------------------------------------------------------

if [[ ${#BLOCKS[@]} -eq 0 ]]; then
    echo "ERROR: BLOCK_SIZES must not be empty." >&2
    exit 1
fi

declare -A SEEN_BLOCKS=()

for BLOCK in "${BLOCKS[@]}"; do
    case "$BLOCK" in
        2|4|8|16|32)
            ;;
        *)
            echo "ERROR: Unsupported block size: $BLOCK" >&2
            echo "Allowed values: 2 4 8 16 32" >&2
            exit 1
            ;;
    esac

    if [[ -n "${SEEN_BLOCKS[$BLOCK]:-}" ]]; then
        echo "ERROR: Duplicate block size: $BLOCK" >&2
        exit 1
    fi

    SEEN_BLOCKS[$BLOCK]=1
done

if [[ -n "${SIZES:-}" ]]; then
    read -r -a REQUESTED_SIZES <<< "$SIZES"

    if [[ ${#REQUESTED_SIZES[@]} -eq 0 ]]; then
        echo "ERROR: SIZES must not be empty." >&2
        exit 1
    fi

    declare -A SEEN_SIZES=()

    for N in "${REQUESTED_SIZES[@]}"; do
        if ! [[ "$N" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: Invalid matrix size: $N" >&2
            exit 1
        fi

        if [[ -n "${SEEN_SIZES[$N]:-}" ]]; then
            echo "ERROR: Duplicate matrix size: $N" >&2
            exit 1
        fi

        SEEN_SIZES[$N]=1
    done
fi

# ---------------------------------------------------------------------------
# Create a unique directory for this experiment batch.
# ---------------------------------------------------------------------------

RUN_TIMESTAMP="$(date -u +%Y%m%dT%H%M%S.%N)"

RUN_HASH="$(
    printf '%s|%s|%s|%s' \
        "$RUN_TIMESTAMP" \
        "$SCRIPT_DIR" \
        "${HOSTNAME:-unknown}" \
        "$$" |
        sha256sum | cut -c1-10
)"

BATCH_ID="${RUN_TIMESTAMP}_${RUN_HASH}"
BATCH_DIR="$RESULTS_DIR/batch_$BATCH_ID"

SUMMARY="$BATCH_DIR/summary.csv"
FAILED_LIST="$BATCH_DIR/failed.txt"
MANIFEST="$BATCH_DIR/manifest.txt"

mkdir -p "$BATCH_DIR"

echo "============================================================"
echo "CUDA Lab 03 benchmark"
echo "============================================================"
echo "Batch ID:        $BATCH_ID"
echo "Batch directory: $BATCH_DIR"
echo "Block sizes:     ${BLOCKS[*]}"
echo "Matrix sizes:    ${SIZES:-from executable configuration}"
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

    echo "Precision configurations:"
    echo "  float: MATRIX_USE_DOUBLE=OFF"
    echo "  double: MATRIX_USE_DOUBLE=ON"
    echo

    echo "Matrix sizes: ${SIZES:-from executable --list-sizes}"
    echo "Block sizes: ${BLOCKS[*]}"
    echo "SKIP_BUILD: ${SKIP_BUILD:-0}"
    echo "CMAKE_ARGS: ${CMAKE_ARGS:-default}"
    echo

    echo "cuBLAS policy:"
    echo "  Enabled only for TILE_SIZE=32."
    echo "  LAB_SKIP_CUBLAS=1 for all other block sizes."
    echo "  cuBLAS result Block field: 0."
    echo

    echo "Build directories:"
    for BUILD in "${BUILDS[@]}"; do
        IFS=':' read -r PRECISION TAG USE_DOUBLE <<< "$BUILD"

        for BLOCK in "${BLOCKS[@]}"; do
            echo "  $PRECISION, BS=$BLOCK: build-$PRECISION-b$BLOCK"
        done
    done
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
        benchmark.ps1 \
        CMakeLists.txt \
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
} > "$MANIFEST"

failures=0

# ---------------------------------------------------------------------------
# Run both precision configurations.
# ---------------------------------------------------------------------------

for BUILD in "${BUILDS[@]}"; do
    IFS=':' read -r PRECISION TAG USE_DOUBLE <<< "$BUILD"

    OUT_DIR="$BATCH_DIR/$PRECISION"
    mkdir -p "$OUT_DIR"

    echo
    echo "============================================================"
    echo "Precision: $PRECISION"
    echo "============================================================"

    # -----------------------------------------------------------------------
    # Iterate over block sizes. Every block size has its own build directory.
    # -----------------------------------------------------------------------

    for BLOCK in "${BLOCKS[@]}"; do

        BUILD_DIR="$SCRIPT_DIR/build-$PRECISION-b$BLOCK"
        EXECUTABLE="$BUILD_DIR/Lab_03"

        echo
        echo "============================================================"
        echo "Precision: $PRECISION | Block: ${BLOCK}x${BLOCK}"
        echo "Build directory: $BUILD_DIR"
        echo "============================================================"

        if [[ "${SKIP_BUILD:-0}" != "1" ]]; then

            echo "Configuring CMake..."

            cmake \
                -S "$SCRIPT_DIR" \
                -B "$BUILD_DIR" \
                -DCMAKE_BUILD_TYPE=Release \
                "${EXTRA_CMAKE[@]}" \
                -DMATRIX_USE_DOUBLE="$USE_DOUBLE" \
                -DMATRIX_TILE_SIZE="$BLOCK"

            echo "Building Lab_03..."

            cmake --build "$BUILD_DIR" --target Lab_03 --parallel

        else
            echo "Build skipped (SKIP_BUILD=1)."
        fi

        if [[ ! -x "$EXECUTABLE" ]]; then
            echo "ERROR: executable not found or not executable:"
            echo "  $EXECUTABLE"
            exit 1
        fi

        # -------------------------------------------------------------------
        # Determine matrix sizes.
        # -------------------------------------------------------------------

        if [[ -n "${SIZES:-}" ]]; then
            MATRIX=("${REQUESTED_SIZES[@]}")
        else
            LIST="$("$EXECUTABLE" --list-sizes)"
            mapfile -t MATRIX <<< "$LIST"
        fi

        if [[ ${#MATRIX[@]} -eq 0 ]]; then
            echo "ERROR: No matrix sizes returned by executable." >&2
            exit 1
        fi

        echo "Matrix sizes: ${MATRIX[*]}"

        {
            echo "$PRECISION BS=$BLOCK actual matrix sizes: ${MATRIX[*]}"
        } >> "$MANIFEST"

        # -------------------------------------------------------------------
        # Run every matrix size for this precision and block size.
        # -------------------------------------------------------------------

        for N in "${MATRIX[@]}"; do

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

                if [[ "$BLOCK" == "32" ]]; then
                    unset LAB_SKIP_CUBLAS
                else
                    export LAB_SKIP_CUBLAS=1
                fi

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
                MESSAGE="$PRECISION N=$N block=$BLOCK exit_code=$rc"

                echo "FAILED: $MESSAGE"
                echo "$MESSAGE" | tee -a "$FAILED_LIST" >&2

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
echo "Batch ID:        $BATCH_ID"
echo "Batch directory: $BATCH_DIR"
echo "Summary CSV:     $SUMMARY"
echo "Failures:        $failures"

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