"""Paired policy-feedback evaluation on M7.1-B and the fixed failure cases."""

import json
from pathlib import Path
from statistics import median

import pandas as pd
from m73_report import KINDS

ROOT = Path("results/btp/m74")
MODES = ("original", "action", "feedback")


def table_row(label, d):
    assert not d.duplicated(["step", "j", "t", "case", "trial", "arm"]).any()
    return (
        "| "
        + " | ".join(
            [str(label), str(len(d))]
            + [f"{d[m + 'Err'].sum()} / {d[m + 'Optimistic'].sum()}" for m in MODES]
        )
        + " |"
    )


def main():
    hold, reg = [], []
    for step in (13000, 16000, 17000):
        p = ROOT / str(step)
        prior = ROOT.parent / "m73"
        if step != 16000:
            prior = prior / str(step)
        for part in ["holdout", 3, 7] if step == 13000 else ["holdout", 9]:
            name = f"eval_{step}_{part}.csv"
            d = pd.read_csv(p / name)
            old = pd.read_csv(prior / name)
            for col in [
                "step",
                "case",
                "j",
                "t",
                "trial",
                "arm",
                "mjSafe",
                "originalSafe",
                "actionSafe",
            ]:
                assert old[col].equals(d[col]), (name, col)
            if part == "holdout":
                hold.append(d)
            else:
                reg.append(d.query("arm!=2"))
    test = pd.concat(hold, ignore_index=True)
    cases = pd.concat(reg, ignore_index=True)
    assert test.mjK.all() and len(test) == 1685 and len(cases) == 192
    out = [
        "# M7.4 冻结 Actor 的闭环反馈试验",
        "",
        "M6 三个检查点独立试训。沿用 M7.3 的同一组索引、种子 73、批量 256、256 次 AdamW 更新和 1e-5 学习率。Actor、Critic 与感知权重保持不变。训练时根据物理姿态重建 PSTM，关节目标重放最大误差低于 1e-6 弧度。独立评测中指令和地形观测根据预测状态重新计算。逐点核验了两版对照与旧记录的判断完全一致。",
        "",
        "每格为误判总数 / 其中误报安全数。安全要求当前踩稳、随后三次换脚连续且观察期内无终止。落脚点来自同一批轨迹，不能视为独立通关回合。",
        "",
        "| 地形或权重 | 样本 | M6 | M7.3 | M7.4 |",
        "|---|---|---|---|---|",
    ]
    for k, name in KINDS.items():
        out.append(table_row(name, test[test.kind == k]))
    out.extend(table_row(step, d) for step, d in test.groupby("step"))
    out.append(table_row("合计", test))
    out += [
        "",
        "## 固定回归",
        "",
        "5 个回合的 6 个落脚时刻，每个时刻 16 组扰动和两个主分支。",
        "",
        "| 案例 | 样本 | M6 | M7.3 | M7.4 |",
        "|---|---|---|---|---|",
    ]
    out.extend(table_row(key, d) for key, d in cases.groupby("case"))
    out.append(table_row("合计", cases))
    for name, d in [("六类留出", test), ("固定回归", cases)]:
        fall = d[d.mjFall == 1]
        out += [
            "",
            f"{name}中，相对 M7.3 纠正 {sum(d.actionErr > d.feedbackErr)} 个误判，新增 {sum(d.actionErr < d.feedbackErr)} 个。MuJoCo 实际跌倒的 {len(fall)} 个窗口中，两版分别判安全 {fall.actionSafe.sum()} 和 {fall.feedbackSafe.sum()} 次。",
        ]
    out += [
        "",
        "## 关节目标绝对误差均值",
        "",
        "单位为毫弧度。每拍对 29 个关节取平均，仅统计相应时段有完整物理记录的窗口。",
        "",
        "| 控制拍 | 样本 | M6 | M7.3 | M7.4 |",
        "|---|---|---|---|---|",
    ]
    for lo, hi in [(1, 1), (2, 8), (9, 32), (33, 72)]:
        v = test[[m + "MAE" + str(hi) for m in MODES]].dropna()
        out.append(
            f"| {lo}–{hi} | {len(v)} | "
            + " | ".join(f"{x * 1000:.5f}" for x in v.mean())
            + " |"
        )
    t = json.loads((ROOT / "bench.json").read_text())
    out += [
        "",
        "## 运行开销",
        "",
        f"本地 RTX 4060 Laptop，固定 128 条轨迹，交替计时 20 对，预热后单次辅助梯度中位数从 {median(t['M73']):.2f} 毫秒变为 {median(t['M74']):.2f} 毫秒。该值不含优化器、物理采集和策略更新。在线每 4 轮启用一次，离线每 4 次模型更新启用一次。未做 L40 全规模计时。",
    ]
    (ROOT / "report.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
