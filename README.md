# 研究A · G1 地形感知与世界模型

[Research A v1.0 研究设计](docs/v1/README.md) · [PSTM 技术设计](docs/v1/PSTM.md) · [训练规范与双卡配置](docs/v1/TRAINING.md) · [M0–M6 实施与验收](docs/v1/ROADMAP.md)

**当前进展 · [E6 在单卡 L40 完成 5,000 轮平地训练](docs/v1/TGI_FLAT.md#e6-单卡-l40-5000-轮)。** 修复横滚坐标、对齐想象 Critic 目标并引入接触力递推后，EMA 在 0.2、0.5、1.0 m/s 指令下各 32 次均走满 20 秒并交替落脚，实际速度分别为 0.182、0.475、0.954 m/s。低速步态曾在 4,000 和 4,500 轮波动，当前结果来自一个训练种子。

GPU 训练使用本仓库基于 mjlab 和 MuJoCo Warp 实现的[在线训练器](scripts/online/train_wm.py)与[物理评估器](scripts/online/evaluate_flat.py)。复现前先看[环境安装](docs/v1/M0_1.md)、[平地并行验证](docs/v1/M0_2.md)和[在线回放](docs/v1/M0_3.md)。下方快速开始用于 CPU 回归。

[训练规范](docs/v1/TRAINING.md)记录了当前实现和 TGI 的差异。平地通过后，再比较真值地形、冻结短时地图和随想象位姿更新的短时地图。

已有成果包括短时地形查询、无图动力学回放、FPM 标签审计、世界模型多步训练和固定查询残差策略闭环。参见[现有接口](docs/README.md)、[实验记录与五种子独立测试](docs/EXPERIMENTS.md)和[v0.7 研究记录](docs/RESEARCH_A.md)。

仓库包含源代码、测试与验证脚本。外部 G1 模型、虚拟环境、仿真结果、视频与本地轨迹未随库发布。文档中的 `results/` 链接指向本地生成物。研究A 使用 128×80 深度、10 Hz 相机和 50 Hz 控制。

## 快速开始

在仓库根目录使用 Python 3.12 和 uv 安装。源码修改会直接生效。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
python -m unittest discover -v
```

| 目录 | 用途 |
|---|---|
| [src/research_a](src/research_a) | 机器人配置、仿真、地形、感知、可微查询、回放与世界模型接口 |
| [scripts](scripts) | 采集、建图与六地形回归入口 |
| [experiments](experiments) | 分主题的对照实验与验证程序 |
| [visualization](visualization) | 同步视频和回放渲染 |
| [tests](tests) | 数值与模块依赖检查 |
| [docs](docs) | [代码结构](docs/ARCHITECTURE.md) · [历史实验](docs/EXPERIMENTS.md) · [版本记录](docs/CHANGELOG.md) |

## 六地形回归

行走采集依赖外部 G1 模型与 ONNX 控制器。先按[路径说明](docs/ARCHITECTURE.md#paths)设置资源。已有地形库和六条日志时可直接运行最后一条命令。生成和采集会写入同名数据，复现实验可用环境变量 `RESEARCH_A_RESULTS` 指向新目录。

```bash
python -m research_a.terrains.library
for i in {0..5}; do
  python -m scripts.collect --angles 0 --patch test_r09_c0$i \
    --output "${RESEARCH_A_RESULTS:-results}/research_a_10hz/logs"
done
python -m scripts.evaluate
```

结果默认保存在 `results/research_a_10hz/`。查看 [10 Hz 回放、查询及接口示例](docs/README.md)。渲染可选依赖用 `uv pip install -e '.[visualization]'` 安装，视频编码还需要系统提供 ffmpeg 和相应字体。
