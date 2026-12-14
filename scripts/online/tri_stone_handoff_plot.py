"""Plot repeated success counts without connecting the two intervention factors."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(root):
    d = pd.read_csv(root / "summary.csv")
    labels = ["立即", "12 步", "20 步", "32 步"]
    mpl.rcParams.update(
        {
            "font.family": "Noto Sans CJK SC",
            "text.color": "#18334c",
            "axes.labelcolor": "#18334c",
            "xtick.color": "#385069",
            "ytick.color": "#385069",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), dpi=150)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.22, top=0.70, wspace=0.22)
    fig.text(
        0.05,
        0.90,
        "提前恢复反馈后，机器人的两只脚表现如何？",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.05,
        0.815,
        "每个条件共 256 组初态与布局组合。柱上数字为两次运行均达标的组数。",
        fontsize=10,
    )
    for ax, key, title in zip(
        axes,
        ["left32", "chain", "third"],
        ["左脚在第二排持续承重", "右脚随后持续承重", "到达第三排"],
        strict=True,
    ):
        ax.set_title(title, fontsize=12, loc="left", pad=8)
        for offset, p, color, name in [
            (-0.19, 0, "#246897", "无纠偏"),
            (0.19, 28, "#bc531e", "完整纠偏"),
        ]:
            vals = d[d.stop == p].sort_values("release")[key].to_numpy()
            bars = ax.bar(
                np.arange(4) + offset, vals, width=0.36, color=color, label=name
            )
            ax.bar_label(bars, padding=2, fontsize=9)
        ax.set_xticks(np.arange(4), labels)
        ax.set_ylim(
            0,
            290
            if key == "left32"
            else max(10, d[d.stop.isin([0, 28])][key].max() * 1.24),
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde5ec", linewidth=0.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4, labelsize=9)
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.14),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.text(0.45, 0.073, "横轴为恢复反馈前的计划步数。各图纵轴刻度不同。", fontsize=9)
    fig.savefig(root / "handoff.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    plot(p.parse_args().root)
