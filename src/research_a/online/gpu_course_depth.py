"""Incremental device-resident depth histories for collection and imagination."""

import torch

from research_a.online.footholds import FootholdPredictor, foothold_input
from research_a.models.rollout import expmap, heading, mv, unpack
from research_a.online.course_depth import DEPTH_AGE, EXPOSURE_STEPS
from research_a.perception.gpu_depth import GpuDepthSurfaces
from research_a.perception.observations import PELVIS_GRID

WINDOW = DEPTH_AGE // EXPOSURE_STEPS + 1
CACHE_FRAMES = 64


def pelvis_query_grid(device, layout):
    grid = torch.as_tensor(PELVIS_GRID, dtype=torch.float32, device=device).clone()
    if layout == "feet":
        # Keep seven midline probes. Columns on either side of the midline
        # form mirrored 7-by-2 patches around (0, +/- 0.11 m).
        grid[:, (0, 1, 3, 4), 0] = torch.linspace(-.30, .30, 7, device=device)[:, None]
        grid[:, (0, 1, 3, 4), 1] = grid.new_tensor([-.16, -.06, .06, .16])
    elif layout != "pelvis":
        raise ValueError(f"Unknown query layout: {layout}")
    return grid.reshape(-1, 2)


class GpuCourseDepth:
    def __init__(
        self, atlas, count, device, replay_capacity=200, actor_batch=0, horizon=32, query_layout="pelvis", fpm_weights=None, command=None, fpm_online=False, truth_map=None, mark_unknown=False
    ):
        self.truth_map = truth_map
        self.mark_unknown = mark_unknown
        self.device = torch.device(device)
        self.archive_size = replay_capacity + DEPTH_AGE + 1
        self.capacity = CACHE_FRAMES if replay_capacity else WINDOW
        self.live_slots = self.capacity * count
        self.branch_shape = (actor_batch, WINDOW + horizon // EXPOSURE_STEPS + 1)
        self.surfaces = None if truth_map is not None else GpuDepthSurfaces(
            atlas, self.live_slots + self.branch_shape[0] * self.branch_shape[1], device
        )
        self.ticks = torch.full(
            (count, self.archive_size), -1, device=device, dtype=torch.long
        )
        self.episodes = torch.full_like(self.ticks, -1)
        self.slot_at = torch.zeros_like(self.ticks, dtype=torch.int32)
        self.position_at = torch.empty(count, self.archive_size, 3, device=device)
        self.rotation_at = torch.empty(count, self.archive_size, 3, 3, device=device)
        self.slot_ticks = torch.full(
            (self.live_slots,), -1, device=device, dtype=torch.long
        )
        self.slot_episodes = torch.full_like(self.slot_ticks, -1)
        self.rows = torch.arange(count, device=device)
        self.sequence = torch.full_like(self.rows, -1)
        self.lag = torch.arange(WINDOW, device=device)
        self.archive_lag = torch.arange(DEPTH_AGE + 1, device=device)
        self.tgi = query_layout == "tgi"
        self.probes = 98 if self.tgi else 35
        self.grid = pelvis_query_grid(device, "feet" if query_layout in ("fpm", "tgi") else query_layout)
        self.predictor = None
        self.fpm_online = fpm_online
        if query_layout in ("fpm", "tgi"):
            self.predictor = FootholdPredictor(online=fpm_online).to(device).eval().requires_grad_(False)
            if fpm_weights is not None:
                self.predictor.load_state_dict(fpm_weights)
            self.command = command
            self.nominal = self.grid.new_tensor([[0, .11], [0, -.11]])
            self.fpm_active = torch.tensor(not fpm_online, device=self.device)
        if self.tgi:
            if not fpm_online:
                raise ValueError("TGI scans require a root-frame online FPM")
            self.nominal = self.grid.new_tensor([[0, .1], [0, -.1]])
            axis = torch.arange(-3, 4, device=device)
            self.patch = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(49, 2)
            self.waist_axes = torch.eye(3, device=device)[[2, 0, 1]]
            self.waist_offset = self.grid.new_tensor([-.0039635, 0, .044])
            self.half_scan = self.grid.new_tensor([.8, .5])
            self.scan_limit = self.grid.new_tensor([32, 20])
        self.physical_exposures = self.imagined_exposures = self.paired_starts = 0
        self.rebuilt_exposures = self.total = self.physical_total = 0
        self.valid = torch.zeros((), device=device, dtype=torch.long)

        self.physical_valid = torch.zeros_like(self.valid)

    @torch.no_grad()
    def features(self, state, refs, command=None):
        positions, rotations = state[:2]
        grid = self.grid
        yaw = heading(rotations)[:, :2, :2]
        if self.predictor is not None:
            inputs = foothold_input(state, self.command(state) if command is None else command)
            # Use identical GEMM shapes for collection and reconstructed imagination starts.
            blocks = []
            for block in inputs.split(128):
                padded = torch.nn.functional.pad(block, (0, 0, 0, 128 - len(block)))
                blocks.append(self.predictor(padded)[:len(block)])
            centers = torch.cat(blocks)
            if self.tgi:
                centers = torch.where(self.fpm_active, centers, self.nominal)
                waist = expmap(state[2][:, 12:15, None] * self.waist_axes)
                yaw_link = rotations @ waist[:, 0]
                torso = positions + mv(yaw_link, self.waist_offset)
                torso_r = yaw_link @ waist[:, 1] @ waist[:, 2]
                foot = positions[:, None] + centers @ rotations[:, :, :2].mT
                sensor_xy = ((foot - torso[:, None]) @ torso_r)[..., :2]
                cells = ((sensor_xy + self.half_scan) / .05).round()[:, :, None] + self.patch
                grid_xy = cells.clamp(min=0).minimum(self.scan_limit) * .05 - self.half_scan
                xy = torso[:, None, :2] + grid_xy.flatten(1, 2) @ heading(torso_r)[:, :2, :2].mT
                if self.truth_map is not None:
                    z = self.truth_map.sample(xy)[1]
                else:
                    z, _ = self.surfaces.read(refs, xy)
                heights = (torso[:, 2:3] - z - .5).nan_to_num(nan=1.).reshape(-1, 2, 49)
                scan = torch.cat((centers, heights), -1).clamp(-1, 1)
                if self.mark_unknown:
                    scan = torch.cat((scan[..., :2], scan[..., 2:].masked_fill(~z.isfinite().reshape(-1, 2, 49), 2.)), -1)
                return scan.flatten(1), z.isfinite().sum()
            if self.fpm_online:
                # Project root-frame (x, y, 0) into the horizontal query frame.
                centers = (centers @ rotations[:, :2, :2].mT) @ yaw
            delta = torch.where(self.fpm_active, centers - self.nominal, 0.0)
            right, left = delta[:, 1], delta[:, 0]
            offsets = torch.stack((right, right, torch.zeros_like(left), left, left), dim=1)
            grid = (grid.view(1, 7, 5, 2) + offsets[:, None]).reshape(-1, 35, 2)
        xy = positions[:, None, :2] + grid @ yaw.mT
        z, _ = self.surfaces.read(refs, xy)
        valid = z.isfinite()
        size = valid.sum(1, keepdim=True)
        measured = z.masked_fill(~valid, 0)
        mean = measured.sum(1, keepdim=True) / size.clamp_min(1)
        features = torch.cat(
            ((10 * (measured - mean)).masked_fill(~valid, 0), valid.float() - 1), dim=1
        )
        return features, size.sum()

    @torch.no_grad()
    def query(self, state, refs, command=None, *, physical=False):
        features, valid = self.features(state, refs) if command is None else self.features(state, refs, command)
        if physical:
            self.physical_valid += valid
            self.physical_total += len(features) * self.probes
        self.valid += valid
        self.total += len(features) * self.probes
        return features

    @torch.no_grad()
    def observe(self, raw, steps, episodes, tick):
        state = unpack(raw)
        if self.truth_map is not None:
            return self.query(state, None, physical=True)
        position, rotation = state[:2]
        exposed = (steps % EXPOSURE_STEPS == 0).nonzero().flatten()
        self.sequence[exposed] += 1
        slots = (exposed * self.capacity + self.sequence[exposed] % self.capacity).int()
        self.surfaces.write(slots, position[exposed], rotation[exposed])
        self.physical_exposures += len(exposed)
        self.slot_ticks[slots] = tick
        self.slot_episodes[slots] = episodes[exposed]
        stamp = tick % self.archive_size
        if len(exposed):
            self.ticks[exposed, stamp] = tick
            self.episodes[exposed, stamp] = episodes[exposed]
            self.slot_at[exposed, stamp] = slots
            self.position_at[exposed, stamp] = position[exposed]
            self.rotation_at[exposed, stamp] = rotation[exposed]
        recent = self.sequence[:, None] - self.lag
        refs = (self.rows[:, None] * self.capacity + recent % self.capacity).int()
        valid = (recent >= 0) & (self.slot_episodes[refs] == episodes[:, None])
        valid &= self.slot_ticks[refs] >= tick - DEPTH_AGE
        return self.query(state, refs.masked_fill(~valid, -1).contiguous(), physical=True)

    @torch.no_grad()
    def branch(self, replay, batch):
        starts = batch["start"]
        if self.truth_map is not None:
            empty = starts[:, None][:, :0]
            return GpuImaginedDepth(self, empty, empty, starts, starts, None, empty)
        rows = batch["env"]
        slots = starts % replay.capacity
        episodes = replay.data["episode"][slots, rows]
        steps = replay.data["step"][slots, rows]
        recorded = replay.data["terrain_observation"][slots, rows]
        if len(rows) > self.branch_shape[0]:
            raise ValueError("Actor batch is larger than the depth scratch capacity")
        scratch = self.live_slots + torch.arange(
            len(rows) * self.branch_shape[1], device=self.device, dtype=torch.int32
        ).reshape(len(rows), self.branch_shape[1])
        possible_ticks = starts[:, None] - self.archive_lag
        possible = possible_ticks % self.archive_size
        archived_ticks = self.ticks[rows[:, None], possible]
        valid = (possible_ticks >= 0) & (archived_ticks == possible_ticks)
        valid &= self.episodes[rows[:, None], possible] == episodes[:, None]
        stamps, order = archived_ticks.masked_fill(~valid, -1).topk(WINDOW, dim=1)
        cols = possible.gather(1, order)
        refs = self.slot_at[rows[:, None], cols]
        missing = ((stamps >= 0) & (self.slot_ticks[refs] != stamps)).nonzero()
        which, column = missing.unbind(1)
        row_ids = rows[which]
        col_ids = cols[which, column]
        replacements = scratch[which, column]
        self.surfaces.write(
            replacements,
            self.position_at[row_ids, col_ids],
            self.rotation_at[row_ids, col_ids],
        )
        self.rebuilt_exposures += len(missing)
        refs[which, column] = replacements
        refs.masked_fill_(stamps < 0, -1)
        return GpuImaginedDepth(
            self, refs, stamps, starts, steps, recorded, scratch[:, WINDOW:]
        )

    def metrics(self):
        return dict(
            depth_exposures_physical=self.physical_exposures,
            depth_exposures_imagined=self.imagined_exposures,
            depth_exposures_rebuilt=self.rebuilt_exposures,
            depth_replayed_start_matches=self.paired_starts,
            depth_physical_valid_fraction=int(self.physical_valid) / max(1, self.physical_total),
            depth_imagined_valid_fraction=int(self.valid - self.physical_valid) / max(1, self.total - self.physical_total),
            depth_valid_fraction=int(self.valid) / max(1, self.total),
        )


class GpuImaginedDepth:
    def __init__(self, sensor, refs, stamps, starts, steps, recorded, scratch):
        self.sensor = sensor
        self.refs = refs
        self.stamps = stamps
        self.start = starts
        self.steps = steps
        self.recorded = recorded
        self.scratch = scratch
        self.offset = 0

    @torch.no_grad()
    def __call__(self, state, command=None):
        if self.sensor.truth_map is not None:
            return self.sensor.query(state, None, command)
        now = self.start + self.offset
        if self.offset:
            exposed = (
                ((self.steps + self.offset) % EXPOSURE_STEPS == 0).nonzero().flatten()
            )
            slots = self.scratch[exposed, (self.offset - 1) // EXPOSURE_STEPS]
            self.sensor.surfaces.write(
                slots.contiguous(), state[0][exposed], state[1][exposed]
            )
            self.refs[exposed] = torch.cat((slots[:, None], self.refs[exposed, :-1]), 1)
            self.stamps[exposed] = torch.cat(
                (now[exposed, None], self.stamps[exposed, :-1]), 1
            )
            self.sensor.imagined_exposures += len(exposed)
        refs = self.refs.masked_fill(self.stamps < (now - DEPTH_AGE)[:, None], -1)
        observation = self.sensor.query(state, refs.contiguous()) if command is None else self.sensor.query(state, refs.contiguous(), command)
        if self.offset == 0 and not self.sensor.fpm_online:
            torch.testing.assert_close(observation, self.recorded, rtol=0, atol=0)
            self.sensor.paired_starts += len(observation)
        self.offset += 1
        return observation


class FixedImaginedDepth:
    """Keep exposure scheduling on device so a captured rollout has a fixed shape."""

    def __init__(self, sensor, refs, stamps, starts, steps, scratch):
        self.sensor = sensor
        self.refs, self.stamps = refs, stamps
        self.start, self.steps, self.scratch = starts, steps, scratch
        self.offset = 0
        self.valid = starts.new_zeros(())
        self.exposures = starts.new_zeros(())

    @torch.no_grad()
    def __call__(self, state, command=None):
        if self.sensor.truth_map is not None:
            scan, valid = self.sensor.features(state, None, command)
            self.valid = self.valid + valid
            return scan
        now = self.start + self.offset
        if self.offset:
            active = (self.steps + self.offset) % EXPOSURE_STEPS == 0
            slots = self.scratch[:, (self.offset - 1) // EXPOSURE_STEPS].contiguous()
            self.sensor.surfaces.write_masked(slots, state[0], state[1], active)
            self.refs = torch.where(
                active[:, None],
                torch.cat((slots[:, None], self.refs[:, :-1]), 1),
                self.refs,
            )
            self.stamps = torch.where(
                active[:, None],
                torch.cat((now[:, None], self.stamps[:, :-1]), 1),
                self.stamps,
            )
            self.exposures = self.exposures + active.sum()
        refs = self.refs.masked_fill(self.stamps < (now - DEPTH_AGE)[:, None], -1)
        features, valid = self.sensor.features(state, refs) if command is None else self.sensor.features(state, refs, command)
        self.valid = self.valid + valid
        self.offset += 1
        return features
