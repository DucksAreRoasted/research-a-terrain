"""Matched diagnostics across three M6 checkpoints, preserving M7.1-B arm selection."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path("results/btp/m73")
MODES = ["original", "transfer", "action"]
KINDS = {
    "random_rough": "碎石路",
    "stairs": "楼梯",
    "gaps": "沟壑",
    "stepping_stones": "梅花桩",
    "random_boxes": "箱体",
    "slopes_ridges": "坡脊",
}


def aggregate(d):
    assert not d.duplicated(["step", "j", "t", "case", "trial", "arm"]).any()
    rows = []
    for m in MODES:
        rows.append(f"{d[m + 'Err'].sum()} / {d[m + 'Optimistic'].sum()}")
    return "| " + " | ".join([str(len(d)), *rows]) + " |"


def main():
    hold = []
    reg = []
    for step in (13000, 16000, 17000):
        p = ROOT if step == 16000 else ROOT / str(step)
        hold.append(pd.read_csv(p / f"eval_{step}_holdout.csv"))
        for row in [3, 7] if step == 13000 else [9]:
            reg.append(pd.read_csv(p / f"eval_{step}_{row}.csv").query("arm!=2"))
    test = pd.concat(hold, ignore_index=True)
    cases = pd.concat(reg, ignore_index=True)
    assert len(cases) == 192 and test.mjK.all()
    text = [
        "# M7.3 动作条件下的多次承重转换",
        "",
        "采用 13000、16000、17000 轮的 M6 权重，各自冻结策略、价值和感知网络。按各自存档动作配对训练。短窗组和长窗组每组 256 次 AdamW 更新，学习率 1e-5，批量 256，种子 73。每批一半均匀抽样，一半抽取触地窗口。两组均监督双腿相对运动和 8 拍内承重转换。长窗组每 4 次更新增加一次 128 条轨迹的 72 拍递推。",
        "",
        "表格中每格为误判总数 / 其中误报安全数，越小越好。安全指指定落脚成立、之后连续完成三次换脚，且观察期内没有终止。闭环中 Actor 根据每一步预测更新下一步动作。样本是轨迹中的落脚点，多点可能属于同一回合。",
        "",
        "| 六类留出地形 | 样本 | 原版 | 短窗 | M7.3 |",
        "|---|---|---|---|---|",
    ]
    for kind, name in KINDS.items():
        text.append(f"| {name} " + aggregate(test[test.kind == kind]))
    text.append("| 总体 " + aggregate(test))
    for d in hold:
        text.append(f"| {d.step.iloc[0]} 轮 " + aggregate(d))
    text += [
        "",
        "## 固定回归",
        "",
        "5 个回合共 6 个落脚时刻，沿用 M7.1-B 的两个主分支，每个时刻 16 组扰动。",
        "",
        "| 回归案例 | 样本 | 原版 | 短窗 | M7.3 |",
        "|---|---|---|---|---|",
    ]
    for key, d in cases.groupby("case"):
        text.append(f"| {key} " + aggregate(d))
    text.append("| 总体 " + aggregate(cases))
    text += ["", "## 逐点变化", ""]
    for base in ("original", "transfer"):
        name = "原版" if base == "original" else "短窗"
        text.append(
            f"对比{name}，M7.3 在留出点纠正 {sum(test.actionErr < test[base + 'Err'])} 个误判，新增 {sum(test.actionErr > test[base + 'Err'])} 个误判。"
        )
    counts = []
    for path in (
        ROOT.parent / "m72/baseline/audit.json",
        ROOT / "transfer.audit.json",
        ROOT / "action.audit.json",
    ):
        sw = json.loads(path.read_text())["all"]["switch3"]
        counts.append(f"{sw['sequence']}/{sw['n']}")
    timing = [
        float(line.split()[1])
        for line in (ROOT / "bench.log").read_text().splitlines()
        if line.startswith("ms ")
    ]
    text += [
        "",
        "## 适用范围",
        "",
        f"第 16000 轮的固定动作测试沿用 M7.2 的留出轨迹和 80 毫秒容差，要求取到完整 72 拍。前三次承重转换都命中的窗口为原版 {counts[0]}，短窗 {counts[1]}，M7.3 为 {counts[2]}。固定未来动作与 Actor 闭环重新选动作是不同的评测。",
        "",
        f"本地 RTX 4060 Laptop 上，128 条 72 拍辅助梯度计算用 CUDA Graph 约 {timing[0]:.0f} 毫秒，分块编译后约 {timing[1]:.0f} 毫秒。在线入口按每 4 轮一次调度，离线试训按每 4 次世界模型更新一次调度。没有测量 L40 全规模训练速度或更新后的策略通关率。",
    ]
    (ROOT / "report.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
