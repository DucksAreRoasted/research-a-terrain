"""Summarize repeated physical evaluation and fixed-action transfer checks."""

import itertools
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path("results/btp/m72")
KINDS = {
    "random_rough": "碎石路",
    "stairs": "楼梯",
    "gaps": "沟壑",
    "stepping_stones": "梅花桩",
    "random_boxes": "箱体",
    "slopes_ridges": "坡脊",
    None: "总体",
}


def collect(tag):
    trials = [
        json.loads((ROOT / (tag + n) / "evaluation.json").read_text())
        for n in ("", "2", "3")
    ]
    summary = {}
    for kind in KINDS:

        def selected(x, kind=kind):
            return kind is None or x["kind"] == kind

        episodes = [x for t in trials for x in t["outcomes"] if selected(x)]
        anchors = [
            a
            for t in trials
            for x, steps in zip(t["outcomes"], t["anchors"], strict=True)
            if selected(x)
            for a in steps
        ]

        def rate(k, anchors=anchors):
            n = sum(a["count"] >= k or a["stop"] != "censored" for a in anchors)
            hits = sum(a["count"] >= k for a in anchors)
            return f"{hits / n:.2%} ({hits}/{n})"

        passed = [
            sum(x["passed"] for x in t["outcomes"] if selected(x)) for t in trials
        ]
        edge = sum(x["low_coverage_steps"] for x in episodes) / sum(
            x["steps_with_load"] for x in episodes
        )
        summary[kind] = [" / ".join(map(str, passed)), rate(3), rate(5), f"{edge:.2%}"]
    return summary


def main():
    before, after = collect("baseline"), collect("trained")
    rows = [
        json.loads(s) for s in (ROOT / "run/metrics.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 1500 and rows[-1]["round"] == 17500
    dt = [b["time_s"] - a["time_s"] for a, b in itertools.pairwise(rows[19:])]
    moving = [mean(dt[k : k + 100]) for k in range(len(dt) - 99)]
    lines = [
        "# M7.2 多次承重转换试训",
        "",
        "L40，4096 环境。以 M6 第 16000 轮权重初始化，重新建立优化器与物理回放，训练至 17500 轮。五帧回放，Actor 延续单帧本体输入和 PSTM，世界模型使用真值地形。沿用 M6 的 Actor 结构和奖励，各网络参与训练。",
        "",
        f"从第 21 轮起，平均 {mean(dt):.4f} 秒/轮，中位数 {median(dt):.4f}，P95 {sorted(dt)[int(0.95 * len(dt))]:.4f}，最慢百轮均速 {max(moving):.4f}。单轮超过 0.8 秒共 {sum(x > 0.8 for x in dt)} 次。首轮计时 {rows[0]['time_s']:.1f} 秒，包含编译。含冷启动的训练循环耗时 {rows[-1]['time_s']:.1f} 秒，不含最终写盘。",
        "",
        f"平均 {mean(x['multi_support_fraction'] for x in rows):.2%} 的训练窗口含至少两次有效承重转换。新预测头使用第一拍隐状态，监督未来 72 拍。双脚负载占比及换脚起点按同回合实测力生成，连续 3 拍主承重且至少 100 N 才确认换脚。",
        "",
        "## 六类地形物理闭环",
        "",
        "验证行 1、3、5、7、9，每行每类 4 条指令。种子 111，每版重复同一组 120 回合三次。每类每遍 20 回合，三遍不能当作独立地块。视频取第一次测评的第 9 行曲线指令，成功回合截取地块中段，失败回合显示最后 5 秒。",
        "",
        "| 地形 | M6 通过 | M7.2 通过 | M6 C3 | M7.2 C3 | M6 C5 | M7.2 C5 | M6 低覆盖 | M7.2 低覆盖 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for kind, name in KINDS.items():
        lines.append(
            "| "
            + " | ".join(
                [name]
                + [
                    v
                    for pair in zip(before[kind], after[kind], strict=True)
                    for v in pair
                ]
            )
            + " |"
        )
    lines += [
        "",
        "沿用 M7.0 判据。足部在地块 X 为 1.6 至 6.4 米内，连续 5 拍载荷至少 100 N、覆盖率至少 80%、漂移不超过 2.5 厘米，记作踩稳。C3 和 C5 统计之后 3 或 5 次连续异脚承重，每次间隔至多 0.8 秒，指令方向进度至少 20%。终点截断且无法判断的窗口排除，跌倒计失败。低覆盖统计地块 X 超过 1.85 米后触地时覆盖率低于 75% 的比例。",
        "",
        "## 固定动作下的世界模型",
        "",
        "沿用 M7.1-B 第 16000 轮的独立留出轨迹，抽取位置 1.6 至 6.4 米且仍有完整 72 拍的窗口，每 20 拍取一次。两版世界模型使用相同起点和后续实测控制序列开环递推。按发生顺序检查承重脚和时刻，允许偏差 4 拍（80 毫秒）。表中列出前几次全部命中的比例。该测试排除了较早终止的窗口，不能证明临跌前的安全判断已改善。",
        "",
        "| 版本 | 第一次 | 前两次 | 前三次 |",
        "|---|---|---|---|",
    ]
    for tag in ("baseline", "trained"):
        a = json.loads((ROOT / tag / "audit.json").read_text())["all"]
        vals = []
        for i in range(1, 4):
            t = a[f"switch{i}"]
            vals.append(f"{t['sequence'] / t['n']:.2%} ({t['sequence']}/{t['n']})")
        lines.append(
            "| "
            + ("M6" if tag == "baseline" else "M7.2")
            + " | "
            + " | ".join(vals)
            + " |"
        )
    lines += [
        "",
        f"只使用起点和首个控制量的辅助头，在真实主承重至少 100 N 的时刻判断左右脚，前 8 拍、接下来 24 拍、最后 40 拍分别正确 {a['head_0_8']:.1%}、{a['head_8_32']:.1%}、{a['head_32_72']:.1%}。辅助头仅用于训练。两版相差 1500 轮联合更新，不能单独归因于辅助损失。",
    ]
    lines += [
        "",
        "## 按指令分解",
        "",
        "| 任务 | M6 通过 | M7.2 通过 |",
        "|---|---|---|",
    ]
    groups = [
        [
            x
            for run in ("", "2", "3")
            for x in json.loads((ROOT / (tag + run) / "evaluation.json").read_text())[
                "outcomes"
            ]
        ]
        for tag in ("baseline", "trained")
    ]
    for task, title in [
        ("curve", "曲线"),
        ("reverse", "后退"),
        ("strafe", "横移"),
        ("pivot", "转向"),
        (None, "全部"),
    ]:
        cols = []
        for group in groups:
            samples = [x for x in group if task is None or x["task"] == task]
            cols.append(f"{sum(x['passed'] for x in samples)}/{len(samples)}")
        lines.append("| " + " | ".join([title, *cols]) + " |")
    lines += [
        "",
        "[六类地形曲线回放](trained/six_terrains.mp4) · [横移和转向失败回放](trained/failures.mp4)",
        "",
        "第二段视频依次为楼梯横移、沟壑横移、箱体横移、碎石路转向、楼梯转向、梅花桩转向，均为第一次评测的第 9 行，每段取结束前 5 秒。",
    ]
    (ROOT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
