
#!/usr/bin/env python3
"""Compare CUDA Lab 03 benchmark results between Linux and Windows.

Only rows with Status=OK and Verified=true are used.
Only configurations present on both platforms are compared.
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

PLATFORMS = {
    "Linux": {
        "color": "tab:blue",
        "marker": "o",
        "linestyle": "-",
    },
    "Windows": {
        "color": "tab:orange",
        "marker": "s",
        "linestyle": "--",
    },
}

CONFIG_KEYS = [
    "N",
    "Precision",
    "Strategy",
    "Algorithm",
    "Block",
]

REQUIRED = {
    *CONFIG_KEYS,
    "Status",
    "Verified",
    "GPU_Name",
    "H2D_ms",
    "Kernel_ms",
    "D2H_ms",
    "H2D_GBps",
    "D2H_GBps",
    "TotalMedian_ms",
    "SpeedupNaiveKernel",
    "SpeedupNaiveTotal",
    "SpeedupCPUKernel",
    "SpeedupCPUTotal",
    "GFLOPS_Kernel",
    "GFLOPS_Total",
    "TFLOPS_Kernel",
    "TFLOPS_Total",
}

NUMERIC = [
    "N",
    "Block",
    "H2D_ms",
    "Kernel_ms",
    "D2H_ms",
    "H2D_GBps",
    "D2H_GBps",
    "TotalMedian_ms",
    "SpeedupNaiveKernel",
    "SpeedupNaiveTotal",
    "SpeedupCPUKernel",
    "SpeedupCPUTotal",
    "GFLOPS_Kernel",
    "GFLOPS_Total",
    "TFLOPS_Kernel",
    "TFLOPS_Total",
]


PLOTS = [
    (
        "Kernel_ms",
        "Time (ms)",
        "Kernel execution time",
        "time_kernel",
        True,
    ),
    (
        "TotalMedian_ms",
        "Time (ms)",
        "Total execution time (median)",
        "time_total",
        True,
    ),
    (
        "GFLOPS_Kernel",
        "GFLOPS",
        "GPU throughput — Kernel",
        "gflops_kernel",
        True,
    ),
    (
        "TFLOPS_Kernel",
        "TFLOPS",
        "GPU throughput — Kernel",
        "tflops_kernel",
        True,
    ),
    (
        "GFLOPS_Total",
        "GFLOPS",
        "Effective throughput — Total",
        "gflops_total",
        True,
    ),
    (
        "TFLOPS_Total",
        "TFLOPS",
        "Effective throughput — Total",
        "tflops_total",
        True,
    ),
    (
        "SpeedupNaiveKernel",
        "Speedup (×)",
        "Speedup vs Naive — Kernel",
        "speedup_naive_kernel",
        False,
    ),
    (
        "SpeedupNaiveTotal",
        "Speedup (×)",
        "Speedup vs Naive — Total",
        "speedup_naive_total",
        False,
    ),
    (
        "SpeedupCPUKernel",
        "Speedup (×)",
        "Speedup vs CPU — Kernel",
        "speedup_cpu_kernel",
        False,
    ),
    (
        "SpeedupCPUTotal",
        "Speedup (×)",
        "Speedup vs CPU — Total",
        "speedup_cpu_total",
        False,
    ),
]


def safe_name(value):
    """Convert a label into a filesystem-safe name."""
    return (
        re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
        or "unknown"
    )


def load_csv(path, platform):
    """Load, validate and filter one platform's benchmark CSV."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"{path}: missing CSV columns: "
            f"{', '.join(sorted(missing))}"
        )

    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    verified = (
        df["Verified"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )

    status_ok = (
        df["Status"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("OK")
    )

    df = df[verified & status_ok].copy()
    df = df[df["N"].notna()].copy()

    # Normalize text columns to avoid matching differences caused by spaces.
    for column in ["Precision", "Strategy", "Algorithm"]:
        df[column] = df[column].astype(str).str.strip()

    df["Platform"] = platform
    df["_source_file"] = path.name

    print(
        f"{platform}: loaded {len(df)} verified successful row(s) "
        f"from {path}"
    )

    return df


def prepare_paired_data(linux_df, windows_df):
    """Keep only matching configurations and matrix sizes."""

    combined = pd.concat(
        [linux_df, windows_df],
        ignore_index=True,
    )

    # If duplicate records exist for the same platform/configuration,
    # use their median values instead of drawing duplicate lines.
    value_columns = [
        column for column in NUMERIC
        if column in combined.columns and column not in CONFIG_KEYS
    ]

    grouping_keys = ["Platform"] + CONFIG_KEYS

    paired = (
        combined
        .groupby(grouping_keys, dropna=False, as_index=False)[value_columns]
        .median()
    )

    linux = paired[paired["Platform"] == "Linux"].drop(
        columns=["Platform"]
    )

    windows = paired[paired["Platform"] == "Windows"].drop(
        columns=["Platform"]
    )

    # Inner join ensures that only identical configurations and N values
    # are compared between the two platforms.
    matched = linux.merge(
        windows,
        on=CONFIG_KEYS,
        how="inner",
        suffixes=("_Linux", "_Windows"),
        validate="one_to_one",
    )

    if matched.empty:
        return combined, matched

    # Convert the paired data back to a platform-oriented table.
    # This format is convenient both for plotting and further analysis.
    rows = []

    for _, row in matched.iterrows():
        for platform in ("Linux", "Windows"):
            record = {key: row[key] for key in CONFIG_KEYS}
            record["Platform"] = platform

            for column in value_columns:
                record[column] = row[f"{column}_{platform}"]

            rows.append(record)

    paired_long = pd.DataFrame(rows)

    return combined, paired_long


def finish_plot(fig, output, title):
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")

def plot_bandwidth(group, metric, ylabel, title, output):
    """Plot effective transfer bandwidth for Linux and Windows."""

    data = group[
        group[metric].notna() & (group[metric] > 0)
    ].copy()

    if data.empty:
        return False

    fig, ax = plt.subplots(figsize=(11, 6))

    for platform in ("Linux", "Windows"):
        part = data[data["Platform"] == platform].sort_values("N")

        if part.empty:
            continue

        style = PLATFORMS[platform]

        ax.plot(
            part["N"],
            part[metric],
            label=platform,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2,
            markersize=6,
        )

    ax.set_xlabel("Matrix size N")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted(data["N"].dropna().unique()))
    ax.legend()

    finish_plot(fig, output, title)
    return True


def plot_metric(group, metric, ylabel, title, output, log_y=False):
    """Plot one metric with Linux and Windows on the same axes."""

    data = group[
        group[metric].notna()
        & (group[metric] > 0)
    ].copy()

    if data.empty:
        return False

    fig, ax = plt.subplots(figsize=(11, 6))

    for platform in ("Linux", "Windows"):
        part = data[data["Platform"] == platform].sort_values("N")

        if part.empty:
            continue

        style = PLATFORMS[platform]

        ax.plot(
            part["N"],
            part[metric],
            label=platform,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2,
            markersize=6,
        )

    ax.set_xlabel("Matrix size N")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted(data["N"].dropna().unique()))

    if log_y:
        ax.set_yscale("log")

    ax.legend()
    finish_plot(fig, output, title)

    return True


def plot_transfers(group, output_dir, title_suffix):
    """Plot H2D and D2H transfer times for both platforms."""

    transfer = group[
        group[["H2D_ms", "D2H_ms"]].notna().any(axis=1)
    ].copy()

    if transfer.empty:
        return 0

    fig, ax = plt.subplots(figsize=(11, 6))

    for platform in ("Linux", "Windows"):
        part = transfer[
            transfer["Platform"] == platform
        ].sort_values("N")

        if part.empty:
            continue

        style = PLATFORMS[platform]

        ax.plot(
            part["N"],
            part["H2D_ms"],
            label=f"{platform} — H2D",
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=2,
        )

        ax.plot(
            part["N"],
            part["D2H_ms"],
            label=f"{platform} — D2H",
            color=style["color"],
            marker=style["marker"],
            linestyle=":",
            linewidth=2,
        )

    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Time (ms)")
    ax.set_title(f"Host-device transfer time ({title_suffix})")
    ax.set_xticks(sorted(transfer["N"].dropna().unique()))
    ax.set_yscale("log")
    ax.legend(fontsize=8, ncol=2)

    finish_plot(
        fig,
        output_dir / "time_transfers.png",
        f"Host-device transfer time ({title_suffix})",
    )

    return 1


def render(paired_data, output_root):
    """Generate comparison plots for each matching configuration."""

    if paired_data.empty:
        print(
            "No matching Linux/Windows configurations found. "
            "No comparison plots generated."
        )
        return 0

    total = 0

    # N is intentionally excluded from grouping:
    # each plot shows the full matrix-size series.
    group_keys = [
        "Precision",
        "Strategy",
        "Algorithm",
        "Block",
    ]

    for values, group in paired_data.groupby(
        group_keys,
        dropna=False,
        sort=True,
    ):
        precision, strategy, algorithm, block = values

        block_label = (
            "block0"
            if pd.isna(block) or block == 0
            else f"b{int(block)}"
        )

        label = (
            f"{safe_name(precision)}_"
            f"{safe_name(strategy)}_"
            f"{safe_name(algorithm)}_"
            f"{block_label}"
        )

        folder = output_root / label
        folder.mkdir(parents=True, exist_ok=True)

        print(f"\nComparing: {label}")

        for metric, ylabel, title, suffix, log_y in PLOTS:
            output = folder / f"{suffix}.png"

            if plot_metric(
                group,
                metric,
                ylabel,
                f"{title} ({label})",
                output,
                log_y=log_y,
            ):
                total += 1

        total += plot_transfers(group, folder, label)

        for metric, ylabel, title, suffix in [
            (
                "H2D_GBps",
                "Bandwidth (GB/s)",
                "Host-to-Device transfer bandwidth",
                "bandwidth_h2d",
            ),
            (
                "D2H_GBps",
                "Bandwidth (GB/s)",
                "Device-to-Host transfer bandwidth",
                "bandwidth_d2h",
            ),
        ]:
            if plot_bandwidth(
                group,
                metric,
                ylabel,
                f"{title} ({label})",
                folder / f"{suffix}.png",
            ):
                total += 1

    print(f"\nGenerated {total} comparison plot(s) under: {output_root}")
    return total

def plot_precision_performance(paired_data, output_root):
    """Compare FP32 and FP64 kernel throughput in one figure."""

    data = paired_data[
        paired_data["GFLOPS_Kernel"].notna()
        & (paired_data["GFLOPS_Kernel"] > 0)
    ].copy()

    if data.empty:
        return 0

    total = 0

    group_keys = ["Strategy", "Algorithm", "Block"]

    for values, group in data.groupby(
        group_keys,
        dropna=False,
        sort=True,
    ):
        strategy, algorithm, block = values

        fig, axes = plt.subplots(
            1, 2,
            figsize=(14, 5),
            sharey=False,
        )

        for ax, precision in zip(axes, ("float", "double")):
            precision_data = group[
                group["Precision"].str.lower().isin(
                    {"float", "f32", "fp32"}
                )
                if precision == "float"
                else group["Precision"].str.lower().isin(
                    {"double", "f64", "fp64"}
                )
            ]

            for platform in ("Linux", "Windows"):
                part = precision_data[
                    precision_data["Platform"] == platform
                ].sort_values("N")

                if part.empty:
                    continue

                style = PLATFORMS[platform]

                ax.plot(
                    part["N"],
                    part["GFLOPS_Kernel"],
                    label=platform,
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=2,
                    markersize=5,
                )

            ax.set_title("FP32" if precision == "float" else "FP64")
            ax.set_xlabel("Matrix size N")
            ax.set_ylabel("Kernel performance (GFLOPS)")
            ax.legend()

        block_label = (
            "block0"
            if pd.isna(block) or block == 0
            else f"b{int(block)}"
        )

        label = (
            f"{safe_name(strategy)}_"
            f"{safe_name(algorithm)}_"
            f"{block_label}"
        )

        fig.suptitle(
            f"Kernel performance: FP32 vs FP64 ({label})",
            fontsize=13,
            fontweight="bold",
        )

        output = output_root / f"precision_performance_{label}.png"
        finish_plot(
            fig,
            output,
            f"Kernel performance: FP32 vs FP64 ({label})",
        )
        total += 1

    return total

def plot_static_tiled_block_sizes(paired_data, output_root):
    """Compare Static Tiled kernel time across CUDA block sizes."""

    data = paired_data[
        paired_data["Algorithm"].str.strip().str.lower().eq("static tiled")
        & paired_data["Kernel_ms"].notna()
        & (paired_data["Kernel_ms"] > 0)
    ].copy()

    if data.empty:
        return 0

    total = 0

    for precision, precision_data in data.groupby(
        "Precision",
        sort=True,
    ):
        for strategy, group in precision_data.groupby(
            "Strategy",
            sort=True,
        ):
            fig, axes = plt.subplots(
                1, 2,
                figsize=(14, 5),
                sharey=True,
            )

            for ax, platform in zip(axes, ("Linux", "Windows")):
                part = group[group["Platform"] == platform]

                if part.empty:
                    ax.set_title(f"{platform}: no data")
                    continue

                for block, block_data in part.groupby("Block", sort=True):
                    block_data = block_data.sort_values("N")

                    ax.plot(
                        block_data["N"],
                        block_data["Kernel_ms"],
                        marker="o",
                        linewidth=2,
                        label=f"Block {int(block)}",
                    )

                ax.set_title(platform)
                ax.set_xlabel("Matrix size N")
                ax.set_ylabel("Kernel execution time (ms)")
                ax.legend(title="CUDA block")

            title = (
                f"Static Tiled kernel time vs block size "
                f"({precision}, {strategy})"
            )

            fig.suptitle(title, fontsize=13, fontweight="bold")

            suffix = (
                f"{safe_name(precision)}_"
                f"{safe_name(strategy)}"
            )

            finish_plot(
                fig,
                output_root / f"static_tiled_block_{suffix}.png",
                title,
            )

            total += 1

    return total


def plot_cpu_gpu_speedup(data, output_root):
    """
    Plot CPU/GPU kernel speedup for the fastest custom CUDA algorithm.

    One panel per platform and precision:
      Linux FP32, Linux FP64, Windows FP32, Windows FP64.

    SpeedupCPUKernel is expected to represent CPU_ms / Kernel_ms.
    cuBLAS is excluded because the study concerns custom CUDA kernels.
    """
    if data.empty:
        print("[WARN] No data available for CPU/GPU speedup plot.")
        return 0

    # Keep only the matrix sizes included in the CPU baseline study.
    subset = data[
        data["N"].isin([256, 1024, 2048])
        & data["Precision"].astype(str).str.strip().str.lower().isin(
            {"float", "f32", "float32", "double", "f64", "float64"}
        )
        & data["Kernel_ms"].notna()
        & (data["Kernel_ms"] > 0)
        & data["SpeedupCPUKernel"].notna()
        & (data["SpeedupCPUKernel"] > 0)
    ].copy()

    # Normalize precision names.
    precision_aliases = {
        "float": "FP32",
        "f32": "FP32",
        "float32": "FP32",
        "double": "FP64",
        "f64": "FP64",
        "float64": "FP64",
    }

    subset["PrecisionLabel"] = (
        subset["Precision"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(precision_aliases)
    )

    # Exclude cuBLAS: this figure compares custom CUDA implementations.
    subset = subset[
        ~subset["Algorithm"].astype(str).str.strip().str.lower().isin(
            {"cublas", "cublas gemm", "cublasgemm"}
        )
    ].copy()

    if subset.empty:
        print("[WARN] No valid custom CUDA CPU/GPU speedup data.")
        return 0

    # First aggregate duplicate measurements for each configuration.
    config_keys = [
        "Platform",
        "N",
        "PrecisionLabel",
        "Strategy",
        "Algorithm",
        "Block",
    ]

    grouped = (
        subset.groupby(config_keys, dropna=False, as_index=False)
        .agg({
            "Kernel_ms": "median",
            "SpeedupCPUKernel": "median",
        })
    )

    # Select the fastest custom CUDA configuration for each
    # platform, matrix size and precision.
    best_indices = grouped.groupby(
        ["Platform", "N", "PrecisionLabel"]
    )["Kernel_ms"].idxmin()

    best = grouped.loc[best_indices].copy()
    best = best.sort_values(
        ["Platform", "PrecisionLabel", "N"]
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        sharex=True,
        sharey=False,
    )

    panels = [
        ("Linux", "FP32", axes[0, 0]),
        ("Linux", "FP64", axes[0, 1]),
        ("Windows", "FP32", axes[1, 0]),
        ("Windows", "FP64", axes[1, 1]),
    ]

    for platform, precision, ax in panels:
        part = best[
            (best["Platform"] == platform)
            & (best["PrecisionLabel"] == precision)
        ].sort_values("N")

        if part.empty:
            ax.set_title(f"{platform} — {precision} (no data)")
            ax.grid(True, alpha=0.3)
            continue

        ax.plot(
            part["N"],
            part["SpeedupCPUKernel"],
            marker="o",
            linewidth=2,
            markersize=7,
            color=PLATFORMS[platform]["color"],
            linestyle=PLATFORMS[platform]["linestyle"],
        )

        # Annotate the selected CUDA configuration.
        for _, row in part.iterrows():
            block_label = (
                f"Block {int(row['Block'])}"
                if pd.notna(row["Block"])
                else "Block N/A"
            )
            ax.annotate(
                f"{row['Algorithm']}\n{block_label}",
                (row["N"], row["SpeedupCPUKernel"]),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=7,
            )

        ax.set_title(f"{platform} — {precision}")
        ax.set_xticks([256, 1024, 2048])
        ax.set_xlabel("Matrix size N")
        ax.set_ylabel("CPU/GPU kernel speedup (times)")
        ax.grid(True, which="both", alpha=0.3)

    title = (
        "GPU speedup relative to sequential CPU implementation "
        "(fastest custom CUDA kernels)"
    )

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    output = output_root / "cpu_gpu_speedup.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")
    return 1



def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare CUDA Lab 03 benchmark results "
            "between Linux and Windows."
        )
    )

    parser.add_argument(
        "--linux",
        required=True,
        help="Path to Linux batch summary.csv",
    )

    parser.add_argument(
        "--windows",
        required=True,
        help="Path to Windows batch summary.csv",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="visualisations/platform_comparison",
        help="Output directory for comparison plots",
    )

    args = parser.parse_args()

    try:
        linux_df = load_csv(args.linux, "Linux")
        windows_df = load_csv(args.windows, "Windows")

        combined_data, paired_data = prepare_paired_data(
            linux_df,
            windows_df,
        )

        output_root = Path(args.output)
        output_root.mkdir(parents=True, exist_ok=True)

        if not paired_data.empty:
            paired_csv = output_root / "paired_data.csv"
            paired_data.to_csv(paired_csv, index=False)
            print(f"\nSaved matched data: {paired_csv}")

        linux_configs = linux_df[CONFIG_KEYS].drop_duplicates()
        windows_configs = windows_df[CONFIG_KEYS].drop_duplicates()

        common_configs = linux_configs.merge(
            windows_configs,
            on=CONFIG_KEYS,
            how="inner",
        )

        print("\nComparison summary:")
        print(f"  Linux valid rows:       {len(linux_df)}")
        print(f"  Windows valid rows:     {len(windows_df)}")
        print(f"  Common configurations:  {len(common_configs)}")
        print(f"  Matched data rows:      {len(paired_data)}")

        if paired_data.empty:
            print(
                "\nNo identical configurations and matrix sizes "
                "were found between the two platforms."
            )
            return 0

        render(paired_data, output_root)

        precision_plots = plot_precision_performance(
            paired_data,
            output_root,
        )

        print(f"Generated {precision_plots} FP32/FP64 comparison plot(s).")

        block_plots = plot_static_tiled_block_sizes(
            paired_data,
            output_root,
        )

        print(f"Generated {block_plots} Static Tiled block-size plot(s).")

        cpu_gpu_plots = plot_cpu_gpu_speedup(
            combined_data,
            output_root,
        )

        print(
            f"Generated {cpu_gpu_plots} CPU/GPU speedup plot(s)."
        )

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
