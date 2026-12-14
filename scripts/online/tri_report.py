"""Summarize development cohorts separately. Run tri_analyze and tri_gate first."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def summarize(root):
    lines = [
        "# D8500 · TRI 配对诊断",
        "",
        "冻结 EMA、在线 FPM 和世界模型。所有结果来自本地 MuJoCo Warp 仿真。每行的同一初态重复用于多种地形或动作，场次数不能当成独立训练种子。",
        "",
    ]
    for folder in ("pilot", "guided", "event"):
        path = root / folder
        cfg = json.loads((path / "protocol.json").read_text())
        desc = {
            "pilot": "预设几何，开发集",
            "guided": "预测触地引导编辑，固定第 168 步",
            "event": "相同编辑，独立重置，按场景调整起点",
        }[folder]
        data = read(path, "decisions")
        times = read(path, "timing")
        arms = read(path, "arms")
        lines.extend(
            [
                f"## {desc} · seed {cfg['seed']}",
                "",
                "|场景|窗口起点|首次深度变化|选窗变化|关节响应|触前响应数|首碰覆盖|留足前后时间|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in cfg["cases"]:
            t = [r for r in times if r["case"] == name]

            def med(key, rows):
                v = [float(r[key]) for r in rows if float(r[key]) >= 0]
                return f"{np.median(v):g}" if v else "—"

            a = [r for r in data if r["case"] == name]
            start = cfg.get("forks", {}).get(name, cfg["start"])
            lines.append(
                f"|{name}|{start}|{med('depth_tick', t)}|{med('scan_tick', t)}|{med('target_tick', t)}|"
                + (
                    f"{sum(int(r['precontact_response']) for r in t)}/{len(t)}"
                    if t
                    else "—"
                )
                + f"|{sum(int(r['obstacle_in_window']) for r in a)}/{len(a)}|{sum(int(r['bracketed']) for r in a)}/{len(a)}|"
            )
        lines.extend(
            [
                "",
                "时刻为控制步中位数，每步 20 ms。固定基准身体轨迹，重渲染感知。深度和选窗阈值 1 mm（含未知状态改变），关节目标阈值 0.001 rad。仅统计两条轨迹更早首碰或失败之前的响应。首碰含侧壁。窗口留足时间指至少 6 步准备和 5 个完整后续步。",
                "",
                "|观测条件|局部越障|未失败|",
                "|---|---:|---:|",
            ]
        )
        for mode in (
            "normal",
            "repeat",
            "zero",
            "flat",
            "shuffle",
            "nominal",
            "lag5",
            "lag15",
            "old_view",
            "replay",
        ):
            g = [
                r
                for r in arms
                if r["mode"] == mode and (folder == "pilot" or r["case"] != "base")
            ]
            lines.append(
                f"|{mode}|{sum(int(r['reached']) for r in g)}/{len(g)}|{sum(int(r['survived']) for r in g)}/{len(g)}|"
            )
        a = [r for r in data if folder == "pilot" or r["case"] != "base"]

        def mean(key, sample=a):
            return np.mean([float(r[key]) for r in sample])

        lines.extend(
            [
                "",
                f"样本 {len(a)} 个。模型选出的方案平均预测增益 {mean('wm_gain'):.4f}，物理实测 {mean('real_gain'):.4f}，物理候选最高增益均值 {mean('max_real_gain'):.4f}。零干预重复的收益差绝对值 P95 为 {np.quantile([abs(float(r['sham_gain'])) for r in a], 0.95):.6f}。",
                "",
            ]
        )
        if folder == "pilot":
            continue
        gate = read(path, "gate")
        lines.extend(
            [
                "|筛选方式|采取干预|正收益|负收益|全体平均增益|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method in ("ungated", "screen", "confidence"):
            g = [r for r in gate if r["rule"] == method]
            gains = np.array([float(r["real_gain"]) for r in g])
            lines.append(
                f"|{method}|{sum(r['choice'] != 'normal' for r in g)}/{len(g)}|{sum(gains > 0.005)}|{sum(gains < -0.005)}|{np.mean(gains):.4f}|"
            )
        lines.append("")
        if folder == "event":
            f = np.array(
                [
                    int(r["initial_contact_ms"]) / 20 + cfg["forks"][r["case"]]
                    for r in a
                    if int(r["initial_contact_ms"]) != -1
                ]
            )
            lines.append(
                f"同批首碰时间按固定第 168 步计有 {sum((f >= 174) & (f < 195))}/{len(a)} 留足前后时间。按预定起点计有 {sum(int(r['bracketed']) for r in a)}/{len(a)}。这里只比较时间覆盖。"
            )
    lines.extend(
        [
            "",
            "## 口径与限制",
            "",
            "首批含参考场景，后两批的局部越障与增益统计均剔除重复 base。局部越障要求 308 步结束时未失败且骨盆越过前缘至少 50 cm。收益为 32 步物理评估奖励，折扣 0.99，终止后归零。正负阈值为 ±0.005，筛选不改变已经记录的物理分支。完整运行协议和结论参见仓库 docs/TRI_PILOT.md。",
        ]
    )
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
