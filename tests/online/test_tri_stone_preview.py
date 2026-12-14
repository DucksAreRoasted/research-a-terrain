import numpy as np
import pandas as pd
import pytest

from scripts.online.tri_stone_preview import MODES, design, window
from scripts.online.tri_stone_preview_report import KEY, METRICS, paired


def test_visual_windows():
    for tick in range(300):
        active = np.flatnonzero(window(np.arange(4), tick)).tolist()
        expected = [1] if tick <= 214 else [2] if 220 <= tick <= 269 else []
        assert active == expected


def test_paired_design_and_failure_counts():
    d = pd.concat([design(i)[1] for i in range(2)], ignore_index=True)
    assert len(d) == 512
    assert d.groupby(KEY)["mode"].nunique().eq(len(MODES)).all()
    for metric in METRICS:
        d[metric] = (d["mode"] == "correct") | (d.trial > 0)
    result = paired(d)
    assert result.correct_only.eq(16).all()
    assert result.other_only.eq(0).all()
    assert result.both.eq(112).all()
    with pytest.raises(ValueError, match="Incomplete"):
        paired(d.iloc[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        paired(pd.concat([d, d.iloc[:1]]))
