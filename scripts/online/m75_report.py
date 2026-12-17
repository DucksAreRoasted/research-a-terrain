"""Paired timing and support-option measures. No training or selection on test trials."""

from pathlib import Path

import pandas as pd

ROOT = Path("results/btp/m75")
TIMES = (-10, -5, 0, 5, 13)


def nested():
    d = pd.concat([pd.read_csv(f) for f in ROOT.glob("1*.csv")], ignore_index=True)
    assert len(d) == 3840
    w = d.pivot(
        index=["case", "trial", "early", "ready"], columns="late", values="safe"
    ).reset_index()
    assert len(w) == 384 and not w.isna().any().any()
    w["choices"] = w[list(range(1, 9))].sum(axis=1)
    w["repeat"] = w[0] == w[9]
    w["valid"] = w.repeat & w.ready.eq(1)
    w.to_csv(ROOT / "options.csv", index=False)
    a = w[w.trial >= 16].copy()
    ok = a.groupby(["case", "trial"]).valid.transform("all")
    p = a[ok].pivot(index=["case", "trial"], columns="early", values="choices")
    h = a[ok].pivot(index=["case", "trial"], columns="early", values=0)
    return a, p, h


def timing(d):
    assert not d.duplicated(["case", "trial", "offset", "leg", "probe"]).any()
    results = []
    for (case, offset), g in d.groupby(["case", "offset"]):
        assert len(g) == 640
        ctrl = g[g.probe.isin([0, 9])].groupby("trial").safe
        options = g[~g.probe.isin([0, 9])].pivot(
            index="trial", columns=["leg", "probe"], values="safe"
        )
        assert options.shape == (32, 16)
        # Fixed intervention per case and onset. Resolve ties by column order.
        pick = options.loc[:15].sum().idxmax()
        for trial, r in options.loc[16:].iterrows():
            results.append(
                {
                    "case": case,
                    "offset": offset,
                    "trial": trial,
                    "sham": int(ctrl.sum().loc[trial]),
                    "choices": r.sum(),
                    "fixed": r[pick],
                    "leg": pick[0],
                    "probe": pick[1],
                }
            )
    r = pd.DataFrame(results)
    r["all_fail"] = r.groupby(["case", "trial"]).sham.transform("max") == 0
    return r


def main():
    d = pd.concat(
        [pd.read_csv(f) for f in (ROOT / "timing").glob("1*.csv")], ignore_index=True
    )
    assert len(d) == 27 * 640
    r = timing(d)
    r.to_csv(ROOT / "timing_test.csv", index=False)
    a, p, h = nested()
    lines = [
        "# M7.5 何时还能改变下一步",
        "",
        "全部为冻结 M6 的 MuJoCo 物理分支。沿用事先选出的五个困难回合，包含沟壑、梅花桩、箱体、坡脊。没有用世界模型打分。成功要求指定脚在基准触地前后 6 拍内踩稳、接着连续换脚三次且窗口内未终止。",
        "",
        "## 第一次实验　同一落脚之后的选择",
        "",
        "6 个干预位置，每个位置 32 组初速度扰动、两种提前动作、10 个后续分支，共 3840 条轨迹。后 16 组为新扰动。早期动作来自旧回归，不能用此实验估计新策略的通关率。后续分支于基准触地后第 13 拍开始，使用下一条腿的 8 种动作及两次原策略。分支前核对物理状态、求解器热启动、感知、历史和动作。",
        "",
        f"新扰动共 {len(a)} 个分支起点，已确认踩稳 {a.ready.sum()} 个，原策略两次结论不一致 {sum(~a.repeat)} 个。保留两种提前动作都已踩稳且各自重复结论相同的 {len(p)} 对。原动作与提前干预后，8 个后续动作中成功数平均分别为 {p[0].mean():.2f} 和 {p[1].mean():.2f}。增加 {sum(p[1] > p[0])} 对，减少 {sum(p[1] < p[0])} 对，持平 {sum(p[1] == p[0])} 对。",
        "",
    ]
    for j, label in [(0, "原动作"), (1, "提前干预")]:
        fail = p.loc[h[j] == 0, j]
        lines.append(
            f"{label}后，原策略两次都失败的 {len(fail)} 组中，有 {sum(fail > 0)} 组至少一种后续调整能成功，有 {sum(fail >= 2)} 组至少两种能成功。"
        )
    lines += [
        "",
        "## 第二次实验　只改变介入时点",
        "",
        "另取 32 组初速度扰动，每个时点对两条腿分别做 8 种相同幅度的动作调整，持续 8 拍，另有 4 条无调整对照。共 27 个场景与时点组合、17280 条轨迹。时间相对未干预轨迹的触地拍，不是干预后的实际触地。前 16 组选每个场景和时点的固定动作，后 16 组评分。只保留所有时点的全部对照都失败的配对样本。",
        "",
        "每格为至少一种动作成功的数量 / 提前选定的单个动作成功数量。前者是事后搜索上界，后者知道场景与时点，仍非部署策略。",
        "",
        "| 回合 | 样本 | 前一步 | −200 ms | −100 ms | 0 ms | +100 ms | +260 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    q = r[r.all_fail]

    def cell(g):
        return f"{sum(g.choices > 0)} / {g.fixed.sum()}" if len(g) else "—"

    for key in sorted(r.case.unique()):
        g = q[q.case == key]
        lines.append(
            "| "
            + " | ".join(
                [key, str(g.trial.nunique()), cell(g[g.offset < -10])]
                + [cell(g[g.offset == k]) for k in TIMES]
            )
            + " |"
        )
    lines.append(
        "| 合计 | "
        + str(len(q[q.offset == 0]))
        + " | — | "
        + " | ".join(cell(q[q.offset == k]) for k in TIMES)
        + " |"
    )
    lines += [
        "",
        f"前一步介入仅在箱体和坡脊上有原始锚点，分别为触地前 560 和 600 毫秒。后 16 组中，四次无调整对照有分歧的组合共 {r.sham.between(1, 3).sum()}/{len(r)}。",
        "",
        "结论只适用于所测试的两条腿、动作幅度和时点。没有找到成功动作不能证明不存在其他可行控制。",
    ]
    lines += [
        "",
        "## 固定同一条腿和同一动作，只移动开始时间",
        "",
        "按各场景最早时点的前 16 组选择一次动作，所有时点锁定该腿、幅度和方向。以下为未参与选择且所有无干预对照均失败的样本上的成功数。",
        "",
        "| 回合 | 样本 | 腿及动作编号 | 前一步 | −200 ms | −100 ms | 0 ms | +100 ms | +260 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for case, g in q.groupby("case"):
        a = g.loc[g.offset.idxmin()]
        rows = d[
            (d.case == case)
            & (d.leg == a.leg)
            & (d.probe == a.probe)
            & d.trial.isin(g.trial)
        ]
        counts = rows.groupby("offset").safe.sum()
        previous = str(counts.iloc[0]) if a.offset < -10 else "—"
        leg = "左" if a.leg == 0 else "右"
        lines.append(
            "| "
            + " | ".join(
                [
                    case,
                    str(g.trial.nunique()),
                    leg + str(a.probe),
                    previous,
                    *[str(counts[k]) for k in TIMES],
                ]
            )
            + " |"
        )
    (ROOT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
