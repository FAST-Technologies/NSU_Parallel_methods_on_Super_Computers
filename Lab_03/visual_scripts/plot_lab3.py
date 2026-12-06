#!/usr/bin/env python3
"""CSV plotting utilities for CUDA Lab 03.

Only verified successful benchmark rows are used for performance plots.
Empty CSV cells remain NaN and are not interpreted as zero.
"""

from pathlib import Path
import argparse
import re
import sys

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "savefig.dpi": 250,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

REQUIRED = {
    "N", "Block", "Precision", "Strategy", "Algorithm", "Status", "Verified",
    "GPU_Name", "H2D_ms", "Kernel_ms", "D2H_ms", "TotalMedian_ms",
    "SpeedupNaiveKernel", "SpeedupNaiveTotal",
    "SpeedupPageableKernel", "SpeedupPageableTotal",
    "SpeedupCPUKernel", "SpeedupCPUTotal",
    "GFLOPS_Kernel", "GFLOPS_Total", "TFLOPS_Kernel", "TFLOPS_Total",
    "PeakUtilizationKernel_pct", "PeakUtilizationTotal_pct",
}

NUMERIC = [
    "N", "Block", "H2D_ms", "Kernel_ms", "D2H_ms", "TotalMedian_ms",
    "SpeedupNaiveKernel", "SpeedupNaiveTotal",
    "SpeedupPageableKernel", "SpeedupPageableTotal",
    "SpeedupCPUKernel", "SpeedupCPUTotal",
    "GFLOPS_Kernel", "GFLOPS_Total", "TFLOPS_Kernel", "TFLOPS_Total",
    "PeakUtilizationKernel_pct", "PeakUtilizationTotal_pct",
]

def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unknown"

def load_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing CSV columns: {', '.join(sorted(missing))}")

    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Accept both the C++ true/false output and common CSV boolean spellings.
    verified = df["Verified"].astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes"}
    )
    status_ok = df["Status"].astype(str).str.strip().str.upper().eq("OK")
    df["_valid"] = verified & status_ok
    df["_source"] = path.stem
    return df

def finish_plot(fig, output, title):
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")

def series_label(algorithm, block, source=None, source_legend=False):
    """Keep the CUDA block in the series label; cuBLAS has no user block."""
    algorithm = str(algorithm)
    if algorithm.strip().lower() in {"cublas", "cublas gemm", "cublasgemm"}:
        label = "cuBLAS"
    elif pd.notna(block) and float(block) > 0:
        label = f"{algorithm} (b{int(block)})"
    else:
        label = algorithm
    if source_legend and source:
        label += f" [{source}]"
    return label

def plot_metric(group, metric, ylabel, title, output, log_y=False, source_legend=False):
    data = group[group[metric].notna() & (group[metric] > 0)].copy()
    if data.empty:
        return False

    fig, ax = plt.subplots(figsize=(12, 6.5))
    data = data.sort_values("N")
    for (algorithm, block, source), part in data.groupby(
        ["Algorithm", "Block", "_source"], sort=False, dropna=False
    ):
        label = series_label(algorithm, block, source, source_legend)
        part = part.sort_values("N")
        ax.plot(part["N"], part[metric], marker="o", linewidth=2, label=label)

    ax.set_xlabel("Matrix size N")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted(data["N"].dropna().unique()))
    if log_y:
        ax.set_yscale("log")
    ax.legend(fontsize=8, ncol=2)
    finish_plot(fig, output, title)
    return True

def plot_group(group, output_dir, group_label, source_legend=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    title_suffix = group_label

    plots = [
        ("Kernel_ms", "Time (ms)", "Kernel execution time", "time_kernel", True),
        ("TotalMedian_ms", "Time (ms)", "Total execution time (median)", "time_total", True),
        ("SpeedupNaiveKernel", "Speedup (×)", "Speedup vs Naive — Kernel", "speedup_naive_kernel", False),
        ("SpeedupNaiveTotal", "Speedup (×)", "Speedup vs Naive — Total", "speedup_naive_total", False),
        ("SpeedupPageableKernel", "Speedup (×)", "Speedup vs Pageable — Kernel", "speedup_pageable_kernel", False),
        ("SpeedupPageableTotal", "Speedup (×)", "Speedup vs Pageable — Total", "speedup_pageable_total", False),
        ("SpeedupCPUKernel", "Speedup (×)", "Speedup vs CPU — Kernel", "speedup_cpu_kernel", False),
        ("SpeedupCPUTotal", "Speedup (×)", "Speedup vs CPU — Total", "speedup_cpu_total", False),
        ("GFLOPS_Kernel", "GFLOPS", "GPU throughput — Kernel", "gflops_kernel", True),
        ("GFLOPS_Total", "GFLOPS", "Effective throughput — Total", "gflops_total", True),
        ("TFLOPS_Kernel", "TFLOPS", "GPU throughput — Kernel", "tflops_kernel", True),
        ("TFLOPS_Total", "TFLOPS", "Effective throughput — Total", "tflops_total", True),
        ("PeakUtilizationKernel_pct", "Peak utilization (%)", "Theoretical GPU peak utilization — Kernel", "peak_utilization_kernel", False),
        ("PeakUtilizationTotal_pct", "Peak utilization (%)", "Theoretical GPU peak utilization — Total", "peak_utilization_total", False),
    ]

    made = 0
    for metric, ylabel, title, suffix, log_y in plots:
        filename = output_dir / f"{suffix}.png"
        if plot_metric(
            group, metric, ylabel, f"{title} ({title_suffix})",
            filename, log_y=log_y, source_legend=source_legend
        ):
            made += 1

    # Transfer stages are plotted together because they describe the data path,
    # not the arithmetic throughput. Their durations may overlap for streams.
    transfer = group[group[["H2D_ms", "D2H_ms"]].notna().any(axis=1)].copy()
    if not transfer.empty:
        fig, ax = plt.subplots(figsize=(11, 6))
        for (algorithm, block, source), part in transfer.groupby(
            ["Algorithm", "Block", "_source"], sort=False, dropna=False
        ):
            part = part.sort_values("N")
            label = series_label(algorithm, block, source, source_legend)
            ax.plot(part["N"], part["H2D_ms"], marker="o",
                    label=f"{label} — H2D")
            ax.plot(part["N"], part["D2H_ms"], marker="s", linestyle="--",
                    label=f"{label} — D2H")
        ax.set_xlabel("Matrix size N")
        ax.set_ylabel("Time (ms)")
        ax.set_yscale("log")
        ax.set_xticks(sorted(transfer["N"].dropna().unique()))
        ax.set_title(f"Host-device transfer time ({title_suffix})")
        ax.legend(fontsize=7, ncol=2)
        finish_plot(fig, output_dir / "time_transfers.png",
                    f"Host-device transfer time ({title_suffix})")
        made += 1

    return made

def valid_rows(df):
    return df[df["_valid"] & df["N"].notna()].copy()

def render(data, output_root, source_legend=False):
    good = valid_rows(data)
    if good.empty:
        print("No rows with Status=OK and Verified=true; no performance plots generated.")
        return 0

    # Compare algorithms on the same axes for each precision and memory strategy.
    # CUDA block size remains part of each CUDA-kernel series label; cuBLAS is
    # represented once as a block-independent series (Block=0 in the CSV).
    keys = ["Precision", "Strategy"]
    total = 0
    for values, group in good.groupby(keys, dropna=False, sort=True):
        precision, strategy = values
        label = f"{precision}_{safe_name(strategy)}"
        gpu_names = sorted(set(group["GPU_Name"].dropna().astype(str)))
        if gpu_names:
            label += "_" + safe_name(" ".join(gpu_names))
        folder = output_root / label
        total += plot_group(group, folder, label, source_legend=source_legend)

    print(f"Generated {total} plot(s) under: {output_root}")
    return total


def main():
    parser = argparse.ArgumentParser(
        description="Build CUDA Lab 03 plots from a single benchmark CSV file."
    )
    parser.add_argument("csv", help="Input CSV file (single batch summary or run CSV)")
    parser.add_argument("-o", "--output", default="visualisations",
                        help="Output directory (default: visualisations)")
    args = parser.parse_args()

    try:
        data = load_csv(args.csv)
        output = Path(args.output) / Path(args.csv).stem
        render(data, output, source_legend=False)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
