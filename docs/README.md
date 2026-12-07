# 研究A · 统一可微地形查询

> 本页是已有离线接口的使用说明。新在线系统见 [v1.0 设计](v1/README.md)和[阶段验收](v1/ROADMAP.md)。

本模块独立于原有控制和建图代码，无需训练。地图固定在快照时刻的骨盆水平朝向坐标系，x 向前、y 向左，单位 m，yaw 用弧度。高度相对该帧骨盆，观测端计入原有 z_offset。局部栅格为 121×81，间距 2 cm，x ∈ [−0.8,1.6]，y ∈ [−0.8,0.8]。这是原地图的局部裁剪，未覆盖全部前方视野。

请先按[仓库首页](../README.md)安装项目并设置 G1 资源路径。已有六类日志和地形库时，运行 `python -m scripts.evaluate` 可一次生成快照、地形指标、动力学回放和世界模型接口报告。

## 查询

在仓库根目录运行以下 Python 代码。

```python
import numpy as np
from research_a.terrain_query.query import Terrain

data = dict(np.load("results/research_a_10hz/stepping_stones.npz"))
i = 50
m = Terrain.from_replay(data, i)
p = m.query_pelvis()
feet = m.query_feet(data["feet"][i], data["yaw"][i])
patch = m.query_patch([[0.33, 0.11], [0.55, -0.12]], size=(7, 7), resolution=0.04)
q = m.query([[0.213, 0.117], [-0.101, 0.013]])
print(p.height.shape, feet.height.shape, patch.height.shape, q.valid, m.gradient(q.xy))
```

实时调用 Terrain.from_memory(memory, pose, basis) 读取已更新的 ShortTerrainMap。真值调用 Terrain.from_surface(surface, pose, basis)，使用 research_a.terrains.surface.Surface 与 research_a.perception.frames.heading(pose)[1]。两者都冻结当前区域，后续移动要先转换到该帧坐标。一次批量查询同一快照的任意多个点。

- NumPy 接口返回 height、valid、uncertainty_m、age_steps、xy、interior。仅对非零权重顶点检查有效性和高度跨度，跨度超过 5 cm 时拒绝跨层插值。无效高度为 NaN，未知年龄为 −1。U、A 分别取参与顶点最大分歧和最老年龄，缺少证据保留未知。真值图不提供观测年龄与分歧。
- Warp 的 query_wp 和 query_patch_wp 返回高度和掩码，可在 wp.Tape 中对坐标、中心、yaw 和可选高度栅格反传。见 test_terrain.py。固定点阵可使用 query_patch_wp 设置 size 和 resolution，骨盆中心需沿前向平移 0.30 m。先按掩码筛掉无效高度再算损失。离散掩码、U、A 和历史写入不反传。
- gradient 仅在有效单元内部报告 dZ/dXY。网格线上可能有两个单侧导数，返回 NaN。直接调用 Warp 时网格线上由核函数选择单侧或仅保留沿边梯度。原始 7×5 恰好对齐网格节点，移动查询建议在单元内部检验。

## 复现

默认从 10 Hz 日志重建，输出到 results/research_a_10hz。物理 500 Hz、控制 50 Hz、记忆 100 控制步保持不变。已有日志可跳过采集，以下命令重新采集时会覆盖同名 10 Hz 日志。

```bash
# 在仓库根目录执行
export OPENBLAS_NUM_THREADS=1
for i in {0..5}; do
  .venv/bin/python -m scripts.collect --angles 0 --patch test_r09_c0$i --output results/research_a_10hz/logs
done
.venv/bin/python -m scripts.build_maps results/research_a_10hz/logs/*_c??.npz
```

回放和验证两个模块均支持 `--legacy-20hz`，仅在需要重建旧版结果时使用。配对程序需要两组快照及原始日志，按相同时间、深度和坐标核对。

```bash
# 在仓库根目录执行
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m research_a.replay.snapshots
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.query.verify
# 仅在另有历史 20 Hz 数据时执行
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.query.compare_rates
.venv/bin/python -m unittest discover
```

每类一段既有 G1 MuJoCo 行走记录，按相机时刻重建，窗口 100 控制步。每帧 35 个骨盆点、30 个双脚点、两个固定中心的 7×7 局部窗口、256 个随机单元内部点。对照为真实骨盆位姿下的连续碰撞表面，独立于两个栅格。metrics.json 中 all 包含起步和场外，obstacle 仅含障碍区。coverage 分母为真值有表面的点，误差只统计两边都有高度的点，空洞误报分母为真值没有表面的点。truth 指几何光栅化后再查询，observed 包含深度、估计位姿、历史融合和插值误差。

随机点距离单元边界至少 3 mm，中心差分步长 1 mm，任一分量绝对误差超过 0.0003 m/m 算失败。该检查验证双线性插值的导数，不说明重建坡度与物理表面一致。验证使用 Warp CPU，未测实机或 GPU 吞吐。

## v0.4 · 无地图的离线 Replay Buffer

在项目根目录运行 `.venv/bin/python -m experiments.replay.verify_buffer`，会从六条 10 Hz 日志生成并复核 [buffer.npz](../results/research_a_10hz/control_replay/buffer.npz)、[逐步对齐表](../results/research_a_10hz/control_replay/steps.csv) 和 [报告](../results/research_a_10hz/control_replay/report.json)。使用现有 G1 XML、MuJoCo、地形库和原 ONNX 控制器做确定性复核，不训练。读取已保存的 buffer 无需重新运行仿真。

```python
from research_a.replay.buffer import ReplayBuffer
from research_a.terrain_query.truth import TerrainQuery, differentiable_snapshot

b = ReplayBuffer.load("results/research_a_10hz/control_replay/buffer.npz")
row = b.get(3, 125)
batch = b.sample(8, horizon=4, rng=19)
query = TerrainQuery()
gt = query.query(batch["terrain_id"], batch["state"])
assert gt["height"].shape == (8, 4, 68)
assert gt["feet"].shape == (8, 4, 2, 5, 3)
snap = differentiable_snapshot(row["terrain_id"], row["state"][:7])
print(row["terrain_id"], row["t"], snap.query_pelvis().height.shape)
```

- `state` 是 MuJoCo 的 qpos[36] + qvel[35]，顺序为骨盆 xyz、四元数 wxyz、29 个关节角、自由关节 6 维速度和 29 个关节速度。日志只直接记录 qpos，qvel 由相同初值、执行目标和仿真步序重放恢复，偏离记录时拒绝导入。不是 Actor 的本体输入或已经归一化的世界模型张量。
- `action` 和 `prev_action` 为 29 维执行器位置目标（rad），不重复应用缩放或默认角偏置。首步上一目标以零占位且 has_prev=False。command 为 [速度指令, 0, 0]，仅适用于本项目现有直行采集器。足部顺序左、右。load 是边界时刻的足部法向载荷（N），contact 由全频载荷按原有 35/10 N 滞回计算。next_state、next_contact 和 next_load 读取同一条轨迹的下个边界。
- 每条轨迹只存一份地形 ID、命令、状态序列、目标序列、载荷、接触和终止元数据。没有图像、地图、采样高程或逐步重复的下一状态。所有数组可用 allow_pickle=False 加载。坐标基于地形库 library_v1 的独立块出生点。静态几何来自地形 ID，缓存仅在查询器进程内存在。
- `get(episode_id, step)` 返回单步。默认 len 和 sample 只包含固定 20 ms 转移。sample 在所有合法连续起点上均匀有放回采样，字段前两维为 [B,H]，不会跨轨迹。end_of_full_steps 标记最后一个完整步，done 标记实际结束。若有短尾，使用 `b.get(i, len(b.episodes[i]), include_tail=True)` 单独读取实际 dt 和终止，不能将最后一个完整步提前标为跌倒。当前六条均以失稳终止。
- 连续几何查询接受任意批次的 [36] 或 [71]。height 全部相对当前骨盆 z，单位 m。索引 0 为骨盆正下方，1:36 为骨盆网格，36:38 为两脚碰撞中心正下方，38:68 为左右脚网格。每脚朝向由关节 FK 得到。valid 为有效掩码，空洞为 NaN，使用前先按 valid 处理。索引 36:38 是相对骨盆的地形高度，尚未转换为足底净空。
- 批量真值接口按解析面查询，外边界附近按 MuJoCo 射线处理序列化舍入。这个 NumPy 路径不传梯度。需要对连续位置反传时按需构建 differentiable_snapshot，再调用 query_wp。其 2 cm 栅格受前述插值保护影响，和连续真值的边界语义有区别。二者都不写入 buffer。

## v0.5 · World Model 264 → 72 接口

[实现](../src/research_a/models/world_model.py)使用 NumPy、SciPy 和 MuJoCo，支持单步及 [B,H,...]。输入和输出使用物理单位，未拟合归一化统计量、未创建或训练网络。当前 CPU 参考实现不保留神经网络反向传播图。完整字段和验证方法见[设计文档第 13 节](RESEARCH_A.md#sec13)。

```python
from research_a.replay.buffer import ReplayBuffer
from research_a.models.world_model import WorldModelIO, integrate_state

buffer = ReplayBuffer.load("results/research_a_10hz/control_replay/buffer.npz")
batch = buffer.sample(4, horizon=32, rng=19)
io = WorldModelIO()
x, target = io.encode_batch(batch)
assert x.shape == (4, 32, 264) and target.shape == (4, 32, 72)
s = batch["state"][:, 0]
for k in range(32):
    s = integrate_state(s, target[:, k, :70])
print(s.shape)
```

运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.world_model.verify_world_model` 更新[总报告](../results/research_a_10hz/world_model_io/report.json)和[逐窗口终点误差](../results/research_a_10hz/world_model_io/endpoints.csv)。仅从已验证的缓冲区读取完整 20 ms 转移。输入构造用 `build_input`，监督标签用 `encode_target`。将来网络输出须先将前 70 维反归一化，最后两维保留 logits，再交给 `decode_output` 得到 71 维状态和左右接触概率。监督标签最后两维是 0/1，不能当作 logits。
