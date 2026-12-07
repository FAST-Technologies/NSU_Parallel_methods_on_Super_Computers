#!/usr/bin/env python3
"""
Create the three additional report graph families for CUDA Lab 03.

Inputs:
  --linux   path to Linux summary.csv
  --windows path to Windows summary.csv

Outputs are written to visualisations/report/ by default.

The script intentionally creates only:
  1. H2D/D2H effective bandwidth vs N (ordinary transfers and Unified Memory
     are shown separately);
  2. double/float execution-time ratio vs N (Kernel_ms and TotalMedian_ms);
  3. TotalMedian_ms vs N for memory strategies, using Static Tiled / float /
     Block=16.

Block-size studies and the existing benchmark plots are not regenerated here.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED_COLUMNS = {
    "N",
    "Precision",
    "Strategy",
    "Algorithm",
    "Block",
    "Status",
    "Verified",
    "H2D_GBps",
    "D2H_GBps",
    "Kernel_ms",
    "TotalMedian_ms",
}

UNIFIED_PATTERN = re.compile(r"unified", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the three additional CUDA Lab 03 report graph families."
    )
    parser.add_argument("--linux", required=True, help="Linux summary.csv path")
    parser.add_argument("--windows", required=True, help="Windows summary.csv path")
    parser.add_argument(
        "--out",
        default="visualisations/report",
        help="Output directory (default: visualisations/report)",
    )
    parser.add_argument(
        "--strategy-algorithm",
        default="Static Tiled",
        help='Algorithm for memory-strategy comparison (default: "Static Tiled")',
    )
    parser.add_argument(
        "--strategy-precision",
        default="double",
        help='Precision for memory-strategy comparison (default: "float")',
    )
    parser.add_argument(
        "--strategy-block",
        type=int,
        default=16,
        help="Block size for memory-strategy comparison (default: 16)",
    )
    return parser.parse_args()


def read_summary(path: str, platform: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"{platform}: CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(
            f"{platform}: missing required CSV columns: {', '.join(missing)}"
        )

    # Normalize values before filtering/grouping.
    df["N"] = pd.to_numeric(df["N"], errors="coerce")
    df["Block"] = pd.to_numeric(df["Block"], errors="coerce")
    for col in ("H2D_GBps", "D2H_GBps", "Kernel_ms", "TotalMedian_ms"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    status_ok = df["Status"].astype(str).str.strip().str.upper().eq("OK")
    verified_ok = (
        df["Verified"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    )
    df = df.loc[status_ok & verified_ok].copy()
    df["Platform"] = platform
    # CSV stores precision as f32/f64; normalize aliases to canonical names.
    precision_aliases = {
        "f32": "float",
        "float32": "float",
        "float": "float",
        "f64": "double",
        "float64": "double",
        "double": "double",
    }
    raw_precision = df["Precision"].astype(str).str.strip().str.lower()
    df["Precision"] = raw_precision.map(precision_aliases).fillna(raw_precision)
    df["Strategy"] = df["Strategy"].astype(str).str.strip()
    df["Algorithm"] = df["Algorithm"].astype(str).str.strip()

    if df.empty:
        raise ValueError(f"{platform}: no rows remain after Status=OK, Verified=true")

    return df


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def save_figure(fig: plt.Figure, out_dir: Path, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def unified_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.contains(UNIFIED_PATTERN, na=False)


def plot_bandwidth(df: pd.DataFrame, out_dir: Path) -> None:
    """
    One figure per platform and direction.
    Each figure has separate panels for conventional transfer strategies and
    Unified Memory strategies, avoiding a misleading direct interpretation of
    Unified Memory GB/s as a plain PCIe memcpy measurement.
    """
    for platform in ("Linux", "Windows"):
        platform_df = df.loc[df["Platform"].eq(platform)]
        if platform_df.empty:
            continue

        for direction, column in (
            ("H2D", "H2D_GBps"),
            ("D2H", "D2H_GBps"),
        ):
            data = platform_df.loc[
                platform_df[column].notna() & (platform_df[column] > 0)
            ].copy()
            if data.empty:
                print(f"[WARN] {platform}: no positive values for {column}; skipped")
                continue

            data["MemoryClass"] = unified_mask(data["Strategy"]).map(
                {True: "Unified Memory", False: "Ordinary transfers"}
            )

            fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
            for ax, memory_class in zip(
                axes, ("Ordinary transfers", "Unified Memory")
            ):
                subset = data.loc[data["MemoryClass"].eq(memory_class)]
                if subset.empty:
                    ax.set_title(f"{memory_class}\n(no data)")
                    ax.set_xlabel("Matrix size N")
                    ax.grid(True, alpha=0.25)
                    continue

                # Median is used defensively if a CSV contains duplicate rows
                # for the same N / strategy.
                grouped = (
                    subset.groupby(["N", "Strategy"], as_index=False)[column]
                    .median()
                    .sort_values("N")
                )
                for strategy, line in grouped.groupby("Strategy"):
                    ax.plot(
                        line["N"],
                        line[column],
                        marker="o",
                        linewidth=1.8,
                        label=strategy,
                    )
                ax.set_title(memory_class)
                ax.set_xlabel("Matrix size N")
                ax.grid(True, which="both", alpha=0.25)
                ax.legend(fontsize=8)

            axes[0].set_ylabel(f"{direction} effective bandwidth (GB/s)")
            fig.suptitle(f"{platform}: {direction} effective bandwidth")
            save_figure(
                fig,
                out_dir,
                f"bandwidth_{platform.lower()}_{direction.lower()}.png",
            )


def make_precision_ratio(df: pd.DataFrame, time_column: str) -> pd.DataFrame:
    """
    Pair float and double rows using identical N, strategy, algorithm and block.
    Duplicate rows, if present, are reduced by median before pairing.
    """
    keys = ["Platform", "N", "Strategy", "Algorithm", "Block", "Precision"]
    subset = df.loc[
        df["Precision"].isin(["float", "double"])
        & df[time_column].notna()
        & (df[time_column] > 0)
    ]

    grouped = (
        subset.groupby(keys, dropna=False, as_index=False)[time_column]
        .median()
    )
    wide = grouped.pivot_table(
        index=["Platform", "N", "Strategy", "Algorithm", "Block"],
        columns="Precision",
        values=time_column,
        aggfunc="first",
    ).reset_index()

    if "float" not in wide.columns or "double" not in wide.columns:
        return pd.DataFrame()

    wide = wide.dropna(subset=["float", "double"]).copy()
    wide["Double_to_Float_Ratio"] = wide["double"] / wide["float"]
    return wide


def plot_precision_ratios(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Build compact figures: one per platform, metric and algorithm.
    Each figure has one panel per memory strategy; lines within a panel
    represent block sizes. This preserves exact float/double pairing without
    producing hundreds of separate image files.
    """
    strategies = sorted(df["Strategy"].dropna().unique().tolist())

    for time_column, label, suffix in (
        ("Kernel_ms", "Kernel time", "kernel"),
        ("TotalMedian_ms", "Total time", "total"),
    ):
        ratio_df = make_precision_ratio(df, time_column)
        if ratio_df.empty:
            print(f"[WARN] No paired float/double data for {time_column}; skipped")
            continue

        for platform in ("Linux", "Windows"):
            platform_df = ratio_df.loc[ratio_df["Platform"].eq(platform)]
            if platform_df.empty:
                continue

            for algorithm in sorted(platform_df["Algorithm"].dropna().unique()):
                alg_df = platform_df.loc[platform_df["Algorithm"].eq(algorithm)]
                fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
                axes_flat = axes.ravel()

                for ax, strategy in zip(axes_flat, strategies):
                    subset = alg_df.loc[alg_df["Strategy"].eq(strategy)]
                    if subset.empty:
                        ax.set_title(f"{strategy}\\n(no paired data)")
                        ax.grid(True, alpha=0.25)
                        continue

                    for block, line in subset.groupby("Block"):
                        line = line.sort_values("N")
                        block_label = (
                            "cuBLAS" if float(block) == 0
                            else f"Block={int(block)}"
                        )
                        ax.plot(
                            line["N"],
                            line["Double_to_Float_Ratio"],
                            marker="o",
                            linewidth=1.5,
                            label=block_label,
                        )

                    ax.axhline(1.0, linestyle="--", linewidth=1, label="ratio = 1")
                    ax.set_title(strategy)
                    ax.grid(True, which="both", alpha=0.25)
                    ax.legend(fontsize=7)

                for ax in axes_flat[len(strategies):]:
                    ax.set_visible(False)

                for ax in axes[-1, :]:
                    ax.set_xlabel("Matrix size N")
                fig.supylabel("T_double / T_float")
                fig.suptitle(f"{platform}: {label} — {algorithm}")
                save_figure(
                    fig,
                    out_dir,
                    f"precision_ratio_{suffix}_{platform.lower()}_"
                    f"{safe_name(str(algorithm))}.png",
                )


def plot_memory_strategy_total(
    df: pd.DataFrame,
    out_dir: Path,
    algorithm: str,
    precision: str,
    block: int,
) -> None:
    for platform in ("Linux", "Windows"):
        subset = df.loc[
            df["Platform"].eq(platform)
            & df["Algorithm"].str.casefold().eq(algorithm.casefold())
            & df["Precision"].eq(precision.casefold())
            & df["Block"].eq(block)
            & df["TotalMedian_ms"].notna()
            & (df["TotalMedian_ms"] > 0)
        ].copy()

        if subset.empty:
            print(
                f"[WARN] {platform}: no rows for memory comparison "
                f"({algorithm}, {precision}, Block={block})"
            )
            continue

        grouped = (
            subset.groupby(["N", "Strategy"], as_index=False)["TotalMedian_ms"]
            .median()
            .sort_values("N")
        )

        fig, ax = plt.subplots(figsize=(9, 5.5))
        for strategy, line in grouped.groupby("Strategy"):
            ax.plot(
                line["N"],
                line["TotalMedian_ms"],
                marker="o",
                linewidth=1.8,
                label=strategy,
            )

        ax.set_xlabel("Matrix size N")
        ax.set_ylabel("Total time (ms)")
        ax.set_title(
            f"{platform}: memory strategies — {algorithm}, "
            f"{precision}, Block={block}"
        )
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
        save_figure(
            fig,
            out_dir,
            f"memory_strategies_total_{platform.lower()}_"
            f"{safe_name(algorithm)}_{precision}_b{block}.png",
        )

def plot_memory_strategy_total_comparison(
    df: pd.DataFrame,
    out_dir: Path,
    algorithm: str,
    precision: str,
    block: int,
) -> None:
    """Compare total execution time for memory strategies on Linux and Windows."""

    platforms = ("Linux", "Windows")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)

    strategies = sorted(df["Strategy"].dropna().unique())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    plotted = False

    for ax, platform in zip(axes, platforms):
        subset = df.loc[
            df["Platform"].eq(platform)
            & df["Algorithm"].str.casefold().eq(algorithm.casefold())
            & df["Precision"].eq(precision.casefold())
            & df["Block"].eq(block)
            & df["TotalMedian_ms"].notna()
            & (df["TotalMedian_ms"] > 0)
        ].copy()

        if subset.empty:
            ax.set_title(f"{platform}: no data")
            ax.set_xlabel("Matrix size N")
            ax.grid(True, alpha=0.25)
            print(
                f"[WARN] {platform}: no rows for comparison "
                f"({algorithm}, {precision}, Block={block})"
            )
            continue

        grouped = (
            subset.groupby(["N", "Strategy"], as_index=False)["TotalMedian_ms"]
            .median()
            .sort_values("N")
        )

        for i, strategy in enumerate(strategies):
            line = grouped.loc[grouped["Strategy"].eq(strategy)]
            if line.empty:
                continue

            ax.plot(
                line["N"],
                line["TotalMedian_ms"],
                marker="o",
                linewidth=1.8,
                color=colors[i % len(colors)],
                label=strategy,
            )
            plotted = True

        ax.set_title(platform)
        ax.set_xlabel("Matrix size N")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Total execution time (ms)")

    fig.suptitle(
        f"Memory strategies comparison — {algorithm}, "
        f"{precision}, Block={block}"
    )

    if plotted:
        save_figure(
            fig,
            out_dir,
            f"memory_strategies_total_comparison_"
            f"{safe_name(algorithm)}_{precision}_b{block}.png",
        )
    else:
        plt.close(fig)
        print("[WARN] No data available for combined memory-strategy plot")


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        linux = read_summary(args.linux, "Linux")
        windows = read_summary(args.windows, "Windows")
        data = pd.concat([linux, windows], ignore_index=True)

        print(f"Linux valid rows:   {len(linux)}")
        print(f"Windows valid rows: {len(windows)}")
        print(f"Output directory:   {out_dir.resolve()}")

        plot_bandwidth(data, out_dir)
        plot_precision_ratios(data, out_dir)
        plot_memory_strategy_total(
            data,
            out_dir,
            args.strategy_algorithm,
            args.strategy_precision,
            args.strategy_block,
        )

        outputs = sorted(out_dir.glob("*.png"))
        print(f"Generated {len(outputs)} report plot(s).")

        plot_memory_strategy_total_comparison(
            data,
            out_dir,
            args.strategy_algorithm,
            args.strategy_precision,
            args.strategy_block,
        )
        return 0

    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
