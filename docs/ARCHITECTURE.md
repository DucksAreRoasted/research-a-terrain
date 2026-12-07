# 研究A 代码结构

从 v0.7.0 起，仓库根目录用于启动命令。通过可编辑安装加载 `src/research_a`，实验与脚本使用 `python -m` 运行。测试和渲染工具放在包外，核心源码不导入这些目录。

| 以前的文件 | 当前入口 | 职责 |
|---|---|---|
| walking_trial.py | [collect](../scripts/collect.py) · [walking](../src/research_a/simulation/walking.py) · [g1](../src/research_a/robots/g1.py) | 分开采集、控制器和 G1 参数 |
| g1_scene.py | [sensors](../src/research_a/simulation/sensors.py) | 共用相机几何及 MuJoCo、Newton 适配 |
| terrain_course.py、terrain_library.py | [geometry](../src/research_a/terrains/geometry.py) · [generator](../src/research_a/terrains/generator.py) · [library](../src/research_a/terrains/library.py) | 公共几何与 MJCF 序列化、生成、课程库及 ID 解析 |
| walking_audit.py、walking_maps.py | [surface](../src/research_a/terrains/surface.py) · [frames](../src/research_a/perception/frames.py) · [build_maps](../scripts/build_maps.py) | 连续表面与航向变换供算法复用，评测独立 |
| terrain_replay.py、short_terrain_map.py | [memory](../src/research_a/perception/memory.py) · [short_map](../src/research_a/perception/short_map.py) | 基线历史和短时地图 |
| research_a/terrain.py、truth.py | [query](../src/research_a/terrain_query/query.py) · [truth](../src/research_a/terrain_query/truth.py) | 可微快照与按需几何查询 |
| research_a/buffer.py、replay.py | [buffer](../src/research_a/replay/buffer.py) · [snapshots](../src/research_a/replay/snapshots.py) | 控制转移与传感器历史分开 |
| research_a/world_model.py | [world_model](../src/research_a/models/world_model.py) | 264 维输入和 72 维输出的编解码 |

<a id="paths"></a>
## 路径与资源

| 环境变量 | 默认值 | 需要的资源 |
|---|---|---|
| G1_PLAYGROUND | `~/LIFT-humanoid/mujoco_playground/mujoco_playground` | 目录中应有 `_src/locomotion/g1/xmls/` 和 `experimental/sim2sim/onnx/g1_policy.onnx` |
| G1_MODEL | `~/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` | 静态回放模型，网格渲染用同级 assets 目录 |
| RESEARCH_A_RESULTS | 当前工作目录下的 `results/` | 生成物默认根目录，显式输入输出参数优先 |

在启动 Python 之前设置变量。外部资源不随仓库分发。历史足部验证产物移到 `results/stone_footholds/`。原来的单台阶附加几何随仿真包分发。Isaac Lab 配置只在已初始化对应环境时导入。

## 验证与扩展

[统一评测](../scripts/evaluate.py) 先从原始日志补建缺失或早于日志的 MuJoCo 位姿回放，再按顺序执行下面四个命令，每步失败即停止。只评测已有日志，不启动训练。

```bash
python -m research_a.replay.snapshots
python -m experiments.query.verify
python -m experiments.replay.verify_buffer
python -m experiments.world_model.verify_world_model
```

新实验放入对应主题目录，跨实验共享的物理量或坐标变换归入源码。新增研究模块时先补测试，再注册评测入口。FPM、自适应查询与想象训练的计划见[研究方案](RESEARCH_A.md#sec10)。
