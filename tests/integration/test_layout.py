"""Guard the source layout and G1 assets without a trained policy."""

import ast
import unittest
import xml.etree.ElementTree as ET
from graphlib import TopologicalSorter
from importlib.resources import files
from pathlib import Path

from research_a.terrains.geometry import KINDS
from research_a.terrains.library import config_from_id, patch_config


class ProjectLayout(unittest.TestCase):
    def test_core_dependencies(self):
        src = Path(__file__).resolve().parents[2] / "src"
        graph = TopologicalSorter()
        for path in (src / "research_a").rglob("*.py"):
            name = ".".join(path.relative_to(src).with_suffix("").parts)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    imports = [node.module or ""]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for dep in imports:
                    self.assertNotIn(
                        dep.partition(".")[0],
                        {"scripts", "experiments", "visualization", "tests"},
                        f"{name} imports {dep}",
                    )
                    if dep.startswith("research_a."):
                        graph.add(name, dep)
        graph.prepare()

    def test_featured_step_resource(self):
        xml = files("research_a.simulation").joinpath("step_features.xml")
        self.assertTrue(ET.fromstring(xml.read_bytes()).findall("geom"))

    def test_shared_terrain_ids(self):
        for col, kind in enumerate(KINDS):
            cfg = config_from_id(f"test_r09_c{col:02d}")
            self.assertEqual(cfg, patch_config("test", 9, col))
            self.assertEqual(cfg.kind, kind)
        for bad_id in ("test_r09_c06", "train_r12_c00", "test_r1_c1"):
            with self.assertRaises(ValueError):
                config_from_id(bad_id)
