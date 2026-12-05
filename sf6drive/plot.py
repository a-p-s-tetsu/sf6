"""時系列CSVをグラフ化する（目視チェック用）。

使い方:
    python -m sf6drive.plot out/xxx_frames.csv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot(df: pd.DataFrame, out: Path, title: str = "") -> None:
    d = df[df["hud"]]
    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    for side, color in (("p1", "tab:red"), ("p2", "tab:blue")):
        axes[0].plot(d["t"], d[f"{side}_drive"], ".", ms=2, color=color, label=side)
        bo = d[d[f"{side}_burnout"]]
        axes[1].plot(bo["t"], bo[f"{side}_recovery"], ".", ms=2, color=color, label=side)
        axes[2].plot(d["t"], d[f"{side}_health"], ".", ms=2, color=color, label=side)
    axes[0].set_ylabel("drive (bars)")
    axes[0].set_ylim(-0.2, 6.3)
    axes[1].set_ylabel("burnout recovery")
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_ylabel("health")
    axes[2].set_xlabel("time (s)")
    if "round" in d.columns:
        for _, r in d.groupby("round"):
            for ax in axes:
                ax.axvspan(r["t"].iloc[0], r["t"].iloc[-1], color="gray", alpha=0.08)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    axes[0].set_title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=80)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    out = args.csv.with_suffix(".png")
    plot(df, out, args.csv.stem)
    print(out)


if __name__ == "__main__":
    main()
