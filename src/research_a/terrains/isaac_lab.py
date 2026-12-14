"""Import inside an initialized Isaac Lab application."""

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from research_a.terrains.generator import generate
from research_a.terrains.geometry import KINDS, SIZE, CourseConfig
from research_a.terrains.library import LEVELS, TRAIN_COLUMNS, patch_config


def course_mesh(difficulty, cfg):
    seed = cfg.seed if cfg.seed is not None else cfg.layout_seed
    parts, origin = generate(CourseConfig(cfg.kind, difficulty, seed, cfg.size))
    return [patch.mesh() for patch in parts], origin


@configclass
class CourseTerrainCfg(SubTerrainBaseCfg):
    function = course_mesh
    kind: str = "random_rough"
    layout_seed: int = 7
    seed: int | None = None


G1_TERRAINS_CFG = TerrainGeneratorCfg(
    size=SIZE,
    num_rows=3,
    num_cols=6,
    curriculum=True,
    seed=7,
    border_width=0.0,
    sub_terrains={kind: CourseTerrainCfg(kind=kind) for kind in KINDS},
)


def library_mesh(difficulty, cfg):
    # Isaac Lab jitters difficulty within each row. Pin each (row,column) to
    # its held manifest entry so both simulators train on identical instances.
    row = min(LEVELS - 1, int(difficulty * LEVELS))
    parts, origin = generate(patch_config("train", row, cfg.column))
    return [part.mesh() for part in parts], origin


@configclass
class LibraryColumnCfg(SubTerrainBaseCfg):
    function = library_mesh
    column: int = 0


G1_LIBRARY_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    num_rows=LEVELS,
    num_cols=len(TRAIN_COLUMNS),
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    seed=7,
    border_width=0.0,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    sub_terrains={
        f"{kind}_{col:02}": LibraryColumnCfg(column=col, proportion=1 / 20)
        for col, kind in enumerate(TRAIN_COLUMNS)
    },
)
