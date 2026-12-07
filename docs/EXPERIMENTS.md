# 地形基线与历史实验

以下命令均从仓库根目录运行。部分历史实验使用不同的传感器频率，当前主线请见[研究A复现说明](README.md)。

## G1 短时地形图回放

在 MuJoCo 与 Newton 中分别用原生射线传感器观测同一套 G1 几何和 12 厘米高的台阶。这个基线使用固定关节姿态和给定的骨盆轨迹，单独测量从前视观测到脚下网格的几何误差。

## 复现

在项目目录运行下列命令。默认从同机的 mjlab_research 项目读取 G1 29 自由度模型。此次模型 XML 的 SHA-256 为 `febdcbeffbbf84051556ae41a5ac1b43fb479a5d76bdb3f54824dbc2721c20aa`。其他机器可使用 `--model /path/to/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` 指定相同模型。仅使用关节、惯性和碰撞几何，无需纹理或 STL。[上游 G1 模型](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m experiments.mapping.static_replay mujoco
.venv/bin/python -m experiments.mapping.static_replay newton
```

## 输入与输出

- 第一版使用虚拟理想深度相机，128 × 80 像素，垂直视场 56°，向下倾斜 47°。相对骨盆前移 15 厘米、上移 35 厘米。这些数值是实验参数，有待实机标定。射线首先击中机体时使用仿真几何编号屏蔽该像素。
- 回放持续 3 秒，采样率 10 Hz，骨盆以固定朝向直行或以 20° 斜向接近台阶。地图按 2.5 厘米分格，保留最近 2 秒观测。只写入骨盆前方 0.35 至 1.75 米、左右各 0.4 米内的返回点。同一细格使用最新一帧的最高返回点。
- 前方 7 × 5 和脚下 5 × 3 都是细地图上的查询点，第一维向前、第二维向左。脚下点以骨盆水平投影为中心，前后各 20 厘米、左右各 12 厘米。查询值使用局部世界坐标系的高程，单位为米。
- `results/<engine>_<angle>deg.npz` 保存逐帧时间、骨盆位置、两个窗口的高度和观测年龄（秒）、脚下地形真值及末帧估计的台阶边缘位置。未知格的高度与年龄均为 NaN。真值仅在评估时使用。
- 终端汇总骨盆到台阶前沿水平纵向距离小于 20 厘米时的脚下有效率、平均绝对误差和最大误差。边缘误差在末帧沿场景中心线计算，用相邻细格跨过半级高度的位置估计边缘。

## 自由行走与位姿对照

真实步态实验改用 MuJoCo Playground 的 G1 29 自由度 feet-only 模型和与之匹配的 ONNX 平地步行策略。默认读取 `~/LIFT-humanoid/mujoco_playground/mujoco_playground`，可用 `--playground` 指定包含 `_src` 与 `experimental` 的目录。此次策略文件 SHA-256 为 `db2eb258494c1297c43d2b9ffa94cdbde97654c2a44cbab0b40fd4b990752a5b`。[原始步行策略与部署接口](https://github.com/google-deepmind/mujoco_playground/tree/main/mujoco_playground/experimental/sim2sim)

```bash
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m scripts.collect
.venv/bin/python -m scripts.build_maps results/walking/*deg.npz
.venv/bin/python -m scripts.build_maps results/walking/*deg.npz --renderer newton
```

- MuJoCo 以 500 Hz 推进自由基座动力学。策略以 50 Hz 给出关节目标，前进速度指令为 0.55 m/s，身体初始航向为 0° 或 20°。策略自身使用仿真局部速度和重力方向。估计器只接收骨盆 IMU、关节角、二值足接触，以及一次已知的复位初姿和零初速。IMU 与编码器均使用理想仿真输出。足底接触取与地形几何接触的法向力，35 N 接通，10 N 断开。
- 陀螺仪积分得到姿态，加速度计在重力补偿后传播 IMU 速度与位置。双时刻持续支撑时，用关节角正运动学计算足底估算支点相对 IMU 的位移，以支点静止约束校正速度。由安装偏移换算骨盆位置。每个物理时刻单独保存传感器与基座真值。
- 在相机的每个时刻，两张地图共用同一帧深度，根据各自位姿写图和查询脚下网格。评价地形取**实际骨盆水平投影和实际航向**下的 15 个点。Newton 以相同的全部关节和基座轨迹重新生成深度。两端都用原始碰撞几何建图，视频使用完整外观网格。
- 评估窗口为实际骨盆沿世界 x 轴距边缘不超过 20 厘米，含接近台阶和接触台阶的帧。脚下高度主指标是已对齐的局部世界高程，JSON 另含减去各自骨盆高度后的误差。边缘距骨盆的有符号距离沿当前水平前向测量：以 5 毫米间隔查询前后各 40 厘米，寻找连续有效细格间唯一一次向上跨过 6 厘米参考高度的位置。该阈值使用了已知级高。地图同时报告边缘在初始世界系 x 轴上的偏移。缺失读数标记为 NaN，对照误差仅统计双方均有效的数据。
- `results/walking/g1_walk_*deg.npz` 保存传感器、关节、深度帧、时间和真值。`*_maps.npz` 保存两路脚下高度、年龄、边缘距离和位姿，地图的第二维依次为真值位姿和估计位姿。`*_maps.json` 保存厘米单位的误差统计。`g1_walk.mp4` 为两条步态的同步回放。

| 接近方向 | 帧数 / 共同有效点 | 世界高程 MAE，真值 / 估计（cm） | 边缘距骨盆 MAE，真值 / 估计（cm） | 世界边缘 x MAE，真值 / 估计（cm） |
|---|---:|---:|---:|---:|
| 0° | 11 / 165 | 0.44 / 1.33 | 1.25 / 0.89 | 1.24 / 6.27 |
| 20° | 9 / 135 | 0.09 / 0.89 | 1.38 / 1.77 | 1.25 / 6.18 |

两条轨迹各运行一次。正面和斜向的评估窗口分别为 2.20–2.70 秒和 2.35–2.75 秒，均早于 2.922 秒和 2.984 秒的失稳终止时刻。失稳按骨盆低于 0.5 米或骨盆上轴与世界上轴的内积低于 0.65 判定。额外尝试 0.35、0.8、1.0 m/s 指令时，同一平地策略也在接触该台阶后失稳。表内只汇总默认 0.55 m/s 的配对试验。

自由行走建图的窗口用策略控制步指定。当前策略为 50 Hz，默认最大观测年龄为 100 步，包含年龄恰好等于上限的格子。相机每 50 个物理步曝光一次，记录曝光所属的控制周期，足下网格的观测年龄仍以秒保存。以下命令采集有凸棱、凸台和圆顶的台面，并评估该轨迹。

```bash
.venv/bin/python -m scripts.collect --step-features
.venv/bin/python -m scripts.build_maps results/walking/*deg_featured.npz --max-age-steps 100
```

## 六类地形课程

`research_a.terrains.generator` 定义以米为单位的有限地形块。默认长 6 m、宽 3 m，起始平地长 1.4 m，终点平台长 0.8 m。面向 +x 出发，MuJoCo / Newton 的世界原点在起始平台上，距起点边界 0.65 m。生成器接受 `kind`、`difficulty`（0 至 1）、`seed` 和 `size`。相同配置复现相同几何。

| 类型参数 | 沿路线的变化 |
| --- | --- |
| `random_rough` | 随机高低节点连接成连续三角面，相邻节点间距约 24 cm，最大高低偏移随难度从 ±1.8 cm 增至 ±10 cm。 |
| `stairs` | 先上再下，每级高 4–16 cm。默认尺寸下，每级踏面前后长 38 cm，最高处为双宽平台。 |
| `gaps` | 多道贯穿路面的横沟，宽 10–42 cm，沟中无承托面。 |
| `stepping_stones` | 支撑石块有平面位置与高度扰动。相邻石块的名义净距 6.5–20.5 cm，中间无承托面。 |
| `random_boxes` | 在连续地面上散布不等长宽的凸台，各方块的高度上限随难度从 5 cm 增至 27 cm。 |
| `slopes_ridges` | 由两段上坡和两段下坡构成双山脊，第一段坡角 6–24°，第二座脊的峰高为第一座的 72%。 |

单独生成场景、采集 G1 自由行走和回放深度的例子如下。独立 XML 可直接交给 MuJoCo 或 Newton 的 MJCF 导入器。此工程的 Newton 回放复用 MuJoCo 的 G1 运动轨迹。

```bash
.venv/bin/python -m research_a.terrains.generator --seed 7 --difficulty 0.5
.venv/bin/python -m scripts.collect --terrain gaps --difficulty 0.5 --seed 7 --angles 0 --output results/terrains/walking
.venv/bin/python -m scripts.build_maps results/terrains/walking/g1_walk_0deg_gaps_d0.5_s7.npz
.venv/bin/python -m scripts.build_maps results/terrains/walking/g1_walk_0deg_gaps_d0.5_s7.npz --renderer newton
.venv/bin/python -m experiments.terrains.check_terrains --difficulty 0.5 --seed 7
```

`experiments.terrains.check_terrains` 对每类场景的 6,327 个垂直探针比较几何定义、MuJoCo 射线和 Newton 相机的支撑掩码及表面高度，另用 Newton XPBD 测试自由落球。此处的地形真值是竖直投影的最高表面。沟壑内的真值为 NaN，步行评估的 `finite_over_void` 统计这些位置中被短时图赋予有限高度的点数。

在已启动的 Isaac Lab 应用里，导入 `research_a.terrains.isaac_lab.G1_TERRAINS_CFG`，交给 `TerrainGenerator(cfg, device="cpu")`，或用作 terrain importer 的 `terrain_generator` 配置。此配置继承官方 `SubTerrainBaseCfg`，回调返回 `(list[trimesh.Trimesh], origin)`；网格采用 Isaac Lab 的正坐标地块约定，复用相同的凸面或方块。示例课程为 3 行难度、6 列等比例子地形，使用相同种子比较各行难度。[Isaac Lab Terrain Generator 接口](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.terrains.html)

## 一张地图上的六条训练路线

运行 `.venv/bin/python -m research_a.terrains.generator --atlas` 生成 `results/terrains/atlas.xml`。MuJoCo 和 Newton 可直接加载同一份 MJCF。默认地图沿 x 长 18 m、沿 y 宽 18 m。六条平行路线沿 +y 依次为随机崎岖、楼梯、沟壑、踏脚石、随机方块和斜坡山脊。沿 +x 依次为入门、中等、困难三段。每段长 6 m，难度分别取最大值的 0、0.5、1 倍；可用 `--difficulty` 设置最大值，默认 1。相邻段的终点和起点平台首尾相连，可沿平地横向换道。

世界原点位于入门随机崎岖路线的起步点。每个地块的起点存为 MJCF site，名为 `spawn_<类型>_<段号>`，段号为 0、1、2。默认尺寸下，起点坐标为 (6 × 段号, 3 × 路线编号, 0) 米，路线编号从 0 起。下例在同一张地图的中等楼梯处启动 G1，并检查拼接后的双引擎地形高度与空洞。

```bash
.venv/bin/python -m scripts.collect --terrain atlas --spawn-site spawn_stairs_1 --angles 0 --output results/terrains/atlas_run
.venv/bin/python -m experiments.terrains.check_terrains --atlas
```

## 8 米地形库与世界模型数据接口

`research_a.terrains.library` 生成三个独立 split。训练图长 96 m、宽 160 m，沿 +x 是 12 个等级，沿 +y 是 20 列。每行六类地形的块数依次为 4、4、4、4、2、2。难度为行号除以 11。验证与测试各有 6 列，分别为 10 行和 20 行，难度均匀映射到同一套 12 级。种子区间分别从 100000、200000、300000 起。各 split 单独导出 atlas.xml，也提供每块独立的碰撞 MJCF。并行环境可独立抽取同一训练块。在 Isaac Lab 中把 `research_a.terrains.isaac_lab.G1_LIBRARY_CFG` 交给地形导入器即可使用同一训练课程。

```bash
.venv/bin/python -m research_a.terrains.library
.venv/bin/python -m experiments.terrains.verify_library train
.venv/bin/python -m experiments.terrains.verify_library validation
.venv/bin/python -m experiments.terrains.verify_library test
.venv/bin/python -m scripts.collect --patch train_r05_c04 --angles 0 --output results/terrain_library/example
.venv/bin/python -m scripts.build_maps results/terrain_library/example/g1_walk_0deg_train_r05_c04.npz --dense-local
```

每块有 1.85–2.00 m 平坦初始化平台，骨盆投影初始位置距地块后边界 0.30 m。崎岖高度幅值为 2–10 cm，楼梯级高 5–18 cm，沟宽 5–30 cm，踏脚石净距 5–25 cm，随机方块高度 3–18 cm，斜坡角 5–20°。随机种子还改变楼梯踏面深度、沟的位置、石块尺寸或脊线位置。碰撞采用具有侧壁的实体；沟和石块之间留空。MuJoCo/Newton 的训练图起点在 (8 × 行号, 8 × 列号, 0) m。Isaac Lab 对整图居中，它与上述坐标系相差一个平移，训练图起点在 (8 × 行号 − 47.7, 8 × 列号 − 76, 0) m。

每个 split 的 `truth.npz` 含 `height[truth_index,x,y]`，单块为 160×160，在格心读取最高碰撞表面。水平间距 5 cm，高度以 5 mm 为一个整数单位，−32768 表示空洞。局部地块左下角相对起步点为 (−0.30, −4.0) m。图块 ID、种子、地图起点、配置、几何 SHA-256 和真值数组索引见 `manifest.json`。用单块做小规模仿真可避免加载整张训练图的全部碰撞体。

`--dense-local` 从深度观测生成局部图，使用估计骨盆位姿、编码器足部正运动学以及控制步保留窗口。前方覆盖 x ∈ [0,3) m、y ∈ [−1.5,1.5) m，输出 `dense_front_height[frame,x,y]` 为 60×60。左右脚各在足底碰撞盒水平中心采样 0.8×0.8 m，输出 `dense_feet_height[frame,left_or_right,x,y]` 为 2×40×40。两种图的轴均沿骨盆水平航向与左向，值为相对估计骨盆的竖直高度（米）。每个高度图配套 `*_age_s`，无有效观测为 NaN。旧日志可通过 `isfinite` 构造有效掩码。碰撞真值属于特权监督数据。

前方短时图使用 60 × 60 个格心。悬浮回放与四通道审计的键名如下，闭环行走日志会加上 `dense_` 前缀。

悬浮回放与 `scripts.build_maps --dense-local` 每帧使用完整的 128×80 深度图，以当前位姿将前方有效观测写入短时地图，默认保留 100 个控制步。写入完成后，从同一份地图按当前骨盆和足部坐标查询下表中的点阵。坐标单位为 cm，x 向前，y 向左。

| 输出 | 原点与航向 | x 采样位置 | y 采样位置 |
|---|---|---|---|
| `pelvis_grid`，7×5 | 骨盆水平投影，随骨盆航向 | −30、−10、10、30、50、70、90 | −40、−20、0、20、40 |
| `sole_grid`，左右各 5×3 | 各足底碰撞盒水平中心，随各脚航向 | −10、−5、0、5、10 | −4、0、4 |

两组点阵均输出下表所列的高度、有效性、不确定性和观测年龄。高度相对地图校正后的骨盆高度，`grid_origin_z` 与同帧 `front_origin_z` 相等。空间不确定性由各自点阵的四邻高度变化得到，并结合历史观测高度差。悬浮模型使用左右各偏移 11 cm 的虚拟脚中心，两脚与骨盆同向。骨盆后两排的 10 个点可读取仍在时间窗内的历史观测，无观测依据处为 NaN。踏脚石整帧基线保存在 `results/sparse_grids/`，35 条固定射线的对照实验保存在 `results/front_sensor_7x5/`。

| 地图量 | 回放键名 | 单位及约定 |
|---|---|---|
| 高度 Z | `front_height` | 相对当前地图骨盆原点的竖直高度，米。加上同帧标量 `front_origin_z` 可还原世界高度。 |
| 有效掩码 V | `front_valid` | 布尔值。为真表示当前或历史深度观测支持该处的地图高度，可包含同一观测表面内的三角插值。空洞和遮挡都可能缺少观测。 |
| 不确定性指标 U | `front_uncertainty_m` | 米。取本格与四邻有效高度的最大差值，以及本格最新高度与窗口内最早可匹配历史表面高度的差值，两者中较大者。有效高度只有一个且无邻格可比较时，U 为 NaN。无组织点云的兼容路径仅计算空间项。 |
| 观测年龄 A | `front_age_s`、`front_age_steps` | 从本格最近一次被采用的观测到查询时刻，分别以秒和实际控制步计。无有效高度时秒为 NaN、步数为 −1；没有可用控制步时间戳时也用 −1。 |

V 为假时 Z、U 均为 NaN。V 为真且 `front_age_s == 0` 表示本帧有观测依据。U 的数值描述高度变化幅度；平坦区域的共同位姿偏差可以使所有观测一致地偏高，U 仍接近零。历史日志已有 Z 和秒龄时可直接恢复 V，完整时序 U 需要重放深度帧。


按地块 ID 采集的自由行走日志额外保存 `interval_joint_target[t]`（从状态 t 到 t+1 持有的关节位置目标）和 `foot_center_world[t,left_or_right,xyz]`（MuJoCo 足底中心真值），以及原有足底载荷、位姿、失稳终止状态。测试时按地形、难度和预测时域分别报告状态预测误差、左右足接触预测误差、脚滑率、跌倒率和落脚位置误差。取得模型预测及多条测试轨迹后再统计这些指标，足底中心在滚动接触时也会移动，脚滑率应以实际接触点的切向速度定义。

## 沟壑误判的位姿对照与禁踩层

在已有六地形回放日志上运行 `.venv/bin/python -m experiments.edges.trench_ablation`（可传 `--directory`）会复用相同深度、曝光时间、关节角、2 cm 脚图和 100 控制步窗口，切换写图与查询位姿。输出在日志目录下的 `ablation/`。报告将空洞查询中的有限高程与禁踩层放行分开计数，同时统计真实支撑面保留率和触地前的整脚结果。完整真值、当前估计、仅水平位置为估计、仅水平位置为真值、真值位姿下使用 1 cm 内部格分别重放；评分使用同一组真实足部坐标。源点低于台面 1 mm 的标签只用于事后追踪沟壁返回。表格里的采样点是重复帧与两只脚的格点查询。

在其他行走采集上，可给 `scripts.build_maps` 添加 `--foothold-margin-cm 4` 生成 `dense_feet_allowed[frame,left_or_right,x,y]`。该开关同时生成稠密高度与年龄。无值或过期的格子、四邻域相邻高度相差超过 4 cm 的边界两侧，以及距这些种子不超过指定半径的格心均禁止落脚。距离在世界细格内计算，查询时包含脚图外侧邻域。回放诊断中的名义脚印内任一点禁踩，整个候选脚印就不能通过；观测高度始终独立保存。

## 任意位置的地形高度与梯度

`research_a.terrain_query.interpolation` 提供前方 60 × 60 高度图的双线性查询。坐标使用骨盆水平航向系，单位是米，x 向前、y 向左。格心支持范围为 x ∈ [0.025, 2.975]、y ∈ [−1.475, 1.475]。查询返回与输入高度相同参考系的 Z，以及该查询的有效掩码。可直接读取悬浮或地图审计的单帧数据：

```python
from front_height_field import sample_front_height

z, valid = sample_front_height(frame["front_height"], frame["front_valid"], [[0.86, -0.12]])
```

默认参与插值的格心均需有效，且最高与最低高度之差至多 0.05 m。格线上只需一条边的两点，精确格心返回该格自身的观测。缺少证据、跨越过大高差或超出格心范围时返回 NaN 与 False。将 `max_jump_m=None` 可查询普通双线性结果，仍尊重有效掩码。此接口只查询 Z，源图的 V、U 和 A 保留逐格语义。

使用自动微分时，将 `float32[60,60]` 高度、`bool[60,60]` 掩码和 `vec2[N]` 坐标放在同一个 Warp 设备上，在 `wp.Tape()` 中调用 `sample_front_height_wp(height, valid, xy)`，并对需要梯度的输入设置 `requires_grad=True`。损失只使用有效查询。有效单元内部可对坐标和四个高度值求导；格线上的法向导数可能跳变，掩码和断边阈值是离散决策。采集和短时建图仍使用原有的深度重建流程。

## 上半身悬浮感知基准

`.venv/bin/python -m experiments.mapping.hover_audit` 在六个第 6/12 级测试块（test_r09_c00–c05）分别运行 S 形与直线扫描。保留真实 G1 上半身网格和骨盆相机，移除左右髋以下的运动链，直接设置骨盆位姿并计算前向运动学。相机沿用骨盆前 0.15 m、上 0.35 m 的安装位置；理想射线保留上半身自遮挡。骨盆距起步世界平面始终为 1 m，俯仰和滚转为零。两条路径均以 x=0.60t 从 0 到 7.20 m，10 Hz 曝光，使用 50 Hz 策略时钟与 100 步记忆。S 形取 y=0.60 sin(2πx/4.8)，航向沿路径切线；直线取 y=0、航向 0。因此两条路径扫描的地面位置与实际弧长也有差别。

直接用已知位姿将深度写图，分别查询 3 m 前方窗口与骨盆投影左右各 11 cm 处的两个虚拟脚窗（0.8 m、2 cm 间距）。统计同一障碍区域内的有效高度绝对误差、支撑面观测覆盖率、空洞报高率和 4 cm 禁踩层的通过率。前方窗口分辨率 5 cm。真值取实际查询坐标处的连续碰撞表面，每条路径每个窗口抽查 256 个位置与 MuJoCo 原生射线核验。高度均为针对已观测支撑点的统计，多帧和重叠窗口会重复计数。悬浮基准没有支撑脚触地或位姿估计器。

结果见 `results/upper_body_hover/<类型>/{s_curve,straight}.json`，S 形另保存逐帧位姿、深度、建图高度（相对骨盆）、真值高度（世界坐标）、观测年龄和禁踩判定。可选渲染依赖 Pillow 与 ffmpeg，运行 `MUJOCO_GL=egl .venv/bin/python -m visualization.render_hover` 可逐地形生成同步视频。
