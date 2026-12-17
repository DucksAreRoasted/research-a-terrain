"""Pair M7.5 physical outcomes with M7.6 predictions and repeated evaluations."""

import json
from pathlib import Path

import pandas as pd
import report_m72 as report

ROOT = Path("results/btp/m76")


def paired():
    source = ROOT.parent / "m75"

    def read(folder):
        return pd.concat(
            [pd.read_csv(f) for f in sorted(folder.glob("1*.csv"))], ignore_index=True
        )

    keys = ["case", "offset", "trial"]
    p = read(ROOT)
    m = read(source / "timing")
    a = p.merge(m, on=keys + ["leg", "probe"], validate="one_to_one")
    assert len(a) == len(p) == 6912
    w = (
        a.merge(
            pd.read_csv(source / "timing_test.csv")[keys + ["all_fail", "fixed"]],
            on=keys,
            validate="many_to_one",
        )
        .query("all_fail")
        .copy()
    )
    g = w.groupby(keys)
    assert len(w) == 6672 and g.size().eq(16).all()
    # Break exact score ties uniformly, including when every branch scores zero.
    best = w.soft.eq(g.soft.transform("max"))
    r = g[["safe", "pred"]].max()
    r["uniform"] = g.safe.mean()
    r["top"] = w[best].groupby(keys).safe.mean()
    r["fixed"] = g.fixed.first()
    # Exact expectation if the winning action came from another perturbation
    # of the same case at exactly the same intervention time.
    w["winner"] = best.astype(float)
    w["winner"] /= w.groupby(keys).winner.transform("sum")
    same = w.groupby(["case", "offset", "leg", "probe"]).winner
    w["swapped"] = (
        w.safe * (same.transform("sum") - w.winner) / (same.transform("size") - 1)
    )
    r["swapped"] = w.groupby(keys).swapped.sum()
    print(r.groupby("offset")[["top", "swapped", "fixed"]].mean())
    r.to_csv(ROOT / "choices.csv")
    print(pd.crosstab(w.safe, w.pred))
    print(
        r.groupby("offset").agg(
            {"safe": ["size", "sum"], "pred": "sum", "uniform": "mean", "top": "mean"}
        )
    )
    print(r.groupby("case").mean())
    print(r.mean())
    return r


def main():
    r = paired()
    logs = pd.read_json(ROOT / "pilot.json")
    normal = logs[~logs.checked]
    bench = json.loads((ROOT / "bench.json").read_text())
    base = report.collect("baseline")
    old = report.ROOT
    try:
        report.ROOT = ROOT
        after = report.collect("physical")
    finally:
        report.ROOT = old
    lines = [
        "# M7.6 共享前缀分支想象",
        "",
        "从 M6 第 16000 轮的 EMA 权重开始，训练集六类地形各采 4 个起点。共享 16 拍，分成 4 条各 32 拍的闭环轨迹。分叉后前 8 拍施加成对关节扰动。只更新前缀的 BTP 决策层，后段使用同权重冻结副本，通过身体状态回传梯度。AdamW，学习率 1e-5，梯度范数上限 1，种子 76，32 次更新。",
        "",
        "## MuJoCo 六类地形",
        "",
        "同一组 120 个任务重复三次。基线使用已有的 M6 评测。C3 和 C5 按承重锚点计算，分别要求连续完成三次和五次换脚，剔除观察期不足的样本。低覆盖比例越低越好。",
        "",
        "|地形|版本|每次通过数|C3|C5|低覆盖|",
        "|---|---|---|---|---|---|",
    ]
    for kind, name in report.KINDS.items():
        for label, stats in [("M6", base), ("M7.6", after)]:
            lines.append("|" + "|".join([name, label, *stats[kind]]) + "|")

    def outcomes(path):
        return pd.DataFrame(
            [
                row
                for suffix in ("", "2", "3")
                for row in json.loads(
                    (path.parent / (path.name + suffix) / "evaluation.json").read_text()
                )["outcomes"]
            ]
        )

    left, right = outcomes(old / "baseline"), outcomes(ROOT / "physical")
    assert left[["task", "patch"]].equals(right[["task", "patch"]])
    lines += [
        "",
        "## 按任务和难度检查跌倒与通关",
        "",
        "|分组|样本数|M6 通过|M7.6 通过|M6 跌倒|M7.6 跌倒|",
        "|---|---|---|---|---|---|",
    ]
    for col in ("task", "difficulty"):
        for key, group in left.groupby(col):
            other = right.loc[group.index]
            label = key if col == "task" else f"难度 {key:.2f}"
            lines.append(
                f"|{label}|{len(group)}|{group.passed.sum()}|{other.passed.sum()}|{group.fell.sum()}|{other.fell.sum()}|"
            )
    lines += [
        "",
        "## 五个困难回合的反事实检查",
        "",
        "使用原检查点及其世界模型，配对 M7.5 留出扰动。仅统计无干预始终失败的样本。每组 16 个候选，成功要求指定脚在参考时刻附近稳定承重，随后连续换脚三次且观察期内未失败。两列有解数按同一硬判据计算。最高分列是用可微代理分数选动作后在 MuJoCo 中的成功率，并列时均选。固定动作由 M7.5 在各案例和时刻的另 16 个扰动上选定。交换扰动列把同一案例同一时刻其他扰动的首选动作应用于当前扰动，取所有这种交换的期望。不同时间共享初态，不能当成独立样本。",
        "",
        "|相对参考触地 ms|组数|MuJoCo 有解|模型有解|均匀抽取|固定动作|交换扰动|最高分|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, b in r.groupby("offset"):
        lines.append(
            f"|{20 * k}|{len(b)}|{b.safe.sum()}|{b.pred.sum()}|{b.uniform.mean():.2%}|{b.fixed.mean():.2%}|{b.swapped.mean():.2%}|{b.top.mean():.2%}|"
        )
    lines += [
        "",
        f"全部 {len(r)} 组中均匀选取成功率 {r.uniform.mean():.2%}，按分数选取 {r.top.mean():.2%}。最早两个时刻各仅覆盖一个案例。",
        "",
        "## 梯度与计算开销",
        "",
        f"只对分叉后的换脚和进度评分，保留全程生存项。冻结后段策略后，前段决策层梯度范数为 {bench['suffix_gradient_norm']:.4f}，把未来扰动归零后梯度差范数为 {bench['suffix_gradient_delta']:.4f}。CUDA Graph 与普通执行的分数和梯度最大绝对差分别为 {bench['score_max_abs']}、{bench['grad_max_abs']}。",
        "",
        f"独立 CUDA Graph 前反传 12 次中位数 {bench['median_ms']:.1f} ms。试训剔除三次额外数值核对后，含历史重建的中位数 {normal.wall.median():.3f} 秒，P90 {normal.wall.quantile(0.9):.3f} 秒。试训部分时段与审计并发。未测 L40 的 4096 环境整体训练。",
    ]
    (ROOT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
