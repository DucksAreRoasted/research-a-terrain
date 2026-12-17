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
        grid[:, (0, 1, 3, 4), 0] = torch.linspace(-0.30, 0.30, 7, device=device)[
            :, None
        ]
        grid[:, (0, 1, 3, 4), 1] = grid.new_tensor([-0.16, -0.06, 0.06, 0.16])
    elif layout != "pelvis":
        raise ValueError(f"Unknown query layout: {layout}")
    return grid.reshape(-1, 2)


class GpuCourseDepth:
    def __init__(
        self,
        atlas,
        count,
        device,
        replay_capacity=200,
        actor_batch=0,
        horizon=32,
        query_layout="pelvis",
        fpm_weights=None,
        command=None,
        fpm_online=False,
        truth_map=None,
        forward_stride=1,
        mark_unknown=False,
        cache_frames=CACHE_FRAMES,
        scan_grad="none",
        query_block=128,
        refresh_imagination=True,
        representation="H",
        m9=False,
        preview_layout="legacy",
        m9_version=1,
    ):
        if query_block < 1:
            raise ValueError("Expected a positive predictor block size")
        if representation not in ("H", "HV", "HVA") or (representation != "H" and query_layout != "tgi"):
            raise ValueError("Expected H, HV or HVA on TGI windows")
        self.preview_layout = preview_layout
        self.m9_v2 = m9 and m9_version == 2
        self.forward_stride = forward_stride
        self.preview = None
        if m9:
            if truth_map is not None or query_layout != "tgi" or representation != "H":
                raise ValueError("M9 needs causal TGI H windows")
            from .m9 import preview_grid
            self.preview = preview_grid(device, preview_layout)
        self.representation = representation
        self.refresh_imagination = refresh_imagination
        self.collection_pending = False
        self.protected_exposures = 0
        self.query_block = query_block
        if scan_grad not in ("none", "height", "fpm", "both"):
            raise ValueError("Unknown observation gradient mode")
        if scan_grad != "none" and query_layout != "tgi":
            raise ValueError("Partial gradients require TGI scans")
        self.scan_grad = scan_grad
        self.truth_map = truth_map
        self.mark_unknown = mark_unknown
        self.device = torch.device(device)
        self.noise_seed = None
        self.archive_size = replay_capacity + DEPTH_AGE + 1
        self.capacity = cache_frames if replay_capacity else WINDOW
        if self.capacity < WINDOW:
            raise ValueError("Live cache must hold one complete exposure window")
        self.live_slots = self.capacity * count
        self.branch_shape = (actor_batch, WINDOW + horizon // EXPOSURE_STEPS + 1)
        self.surfaces = (
            None
            if truth_map is not None
            else GpuDepthSurfaces(
                atlas,
                self.live_slots + self.branch_shape[0] * self.branch_shape[1],
                device,
                bins=72 if m9 else 12,
            )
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
        self.tgi = query_layout == "tgi"
        self.probes = 98 if self.tgi else 35
        self.grid = pelvis_query_grid(
            device, "feet" if query_layout in ("fpm", "tgi") else query_layout
        )
        self.predictor = None
        self.fpm_online = fpm_online
        if query_layout in ("fpm", "tgi"):
            self.predictor = (
                FootholdPredictor(online=fpm_online)
                .to(device)
                .eval()
                .requires_grad_(False)
            )
            if fpm_weights is not None:
                self.predictor.load_state_dict(fpm_weights)
            self.command = command
            self.nominal = self.grid.new_tensor([[0, 0.11], [0, -0.11]])
            self.fpm_active = torch.tensor(not fpm_online, device=self.device)
        if self.tgi:
            if not fpm_online:
                raise ValueError("TGI scans require a root-frame online FPM")
            self.nominal = self.grid.new_tensor([[0, 0.1], [0, -0.1]])
            axis = torch.arange(-3, 4, device=device)
            self.patch = torch.stack(
                torch.meshgrid(axis, axis, indexing="ij"), -1
            ).reshape(49, 2)
            if forward_stride not in (1, 2, 3):
                raise ValueError("Invalid longitudinal grid stride")
            self.patch[:, 0] *= forward_stride
            self.waist_axes = torch.eye(3, device=device)[[2, 0, 1]]
            self.waist_offset = self.grid.new_tensor([-0.0039635, 0, 0.044])
            self.half_scan = self.grid.new_tensor([0.8, 0.5])
            self.scan_limit = self.grid.new_tensor([32, 20])
        self.physical_exposures = self.imagined_exposures = self.paired_starts = 0
        self.rebuilt_exposures = self.cache_requests = self.cache_misses = 0
        self.missing_history = 0
        self.generation = 0
        # Device counters are incremented by graph replay as well as eager calls.
        self.groups = ("physical", "imagined", "start", "pre_event", "terminal")
        self.coverage = torch.zeros(
            len(self.groups), 2, device=device, dtype=torch.long
        )

    def enable_noise(self, n, seed):
        from research_a.online.sensor_noise import calibration, DEPTH_STD_M
        self.noise_seed = seed
        self.calibration = calibration(n, seed, self.device)
        self.surfaces.set_noise(*self.calibration, DEPTH_STD_M)
        self.imu_rng = torch.Generator(device=self.device).manual_seed(seed + 1)

    def camera_keys(self, rows, tick):
        if self.noise_seed is None:
            return None
        from research_a.online.sensor_noise import exposure_keys
        return exposure_keys(rows, tick, self.noise_seed)

    def features(self, state, refs, command=None, *, per_row=False, details=None, ages=None):
        # Preserve outer no_grad during collection. No parameter gradients enter
        # the online predictor from the policy, even when input derivatives flow.
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and self.scan_grad != "none"
        ):
            return self._features(state, refs, command, per_row, details, ages)

    def _features(self, state, refs, command, per_row, details, ages):
        positions, rotations = state[:2]
        grid = self.grid
        yaw = heading(rotations)[:, :2, :2]
        if self.predictor is not None:
            inputs = foothold_input(
                state, self.command(state) if command is None else command
            )
            if self.scan_grad not in ("fpm", "both"):
                inputs = inputs.detach()
            # Use identical GEMM shapes for collection and reconstructed imagination starts.
            blocks = []
            for block in inputs.split(self.query_block):
                pad = self.query_block - len(block)
                padded = torch.nn.functional.pad(block, (0, 0, 0, pad)) if pad else block
                if inputs.requires_grad:
                    params = {
                        k: v.detach() for k, v in self.predictor.named_parameters()
                    }
                    output = torch.func.functional_call(
                        self.predictor, params, (padded,)
                    )
                else:
                    with torch.no_grad():
                        output = self.predictor(padded)
                blocks.append(output[: len(block)])
            centers = torch.cat(blocks)
            if self.tgi:
                centers = torch.where(self.fpm_active, centers, self.nominal)
                waist = expmap(state[2][:, 12:15, None] * self.waist_axes)
                yaw_link = rotations @ waist[:, 0]
                torso = positions + mv(yaw_link, self.waist_offset)
                torso_r = yaw_link @ waist[:, 1] @ waist[:, 2]
                if self.m9_v2:
                    # Invert horizontal foothold labels in the same yaw frames.
                    foot_xy = positions[:, None, :2] + centers @ yaw.mT
                    sensor_xy = (foot_xy - torso[:, None, :2]) @ heading(torso_r)[:, :2, :2]
                else:
                    foot = positions[:, None] + centers @ rotations[:, :, :2].mT
                    sensor_xy = ((foot - torso[:, None]) @ torso_r)[..., :2]
                cells = ((sensor_xy + self.half_scan) / 0.05).round()[
                    :, :, None
                ] + self.patch
                grid_xy = (
                    cells.clamp(min=0).minimum(self.scan_limit) * 0.05 - self.half_scan
                )
                xy = (
                    torso[:, None, :2]
                    + grid_xy.flatten(1, 2) @ heading(torso_r)[:, :2, :2].mT
                )
                # The raster lookup is discrete. Only the explicit relative
                # height and/or center coordinates carry policy derivatives.
                xy = xy.detach()
                if self.truth_map is not None:
                    z = (self.truth_map.nearest_height(xy) if hasattr(self.truth_map, "nearest_height")
                         else self.truth_map.sample(xy)[1])
                    source = None
                else:
                    if self.preview is None:
                        z, source = self.surfaces.read(refs, xy)
                    else:
                        points = self.preview
                        if self.m9_v2 and self.preview_layout == "stride48":
                            from .m9 import smooth_grid
                            points = smooth_grid(points, sensor_xy.detach(), self.forward_stride)
                        elif self.preview_layout == "stride48":
                            from .m9 import complementary_grid
                            points = complementary_grid(points, grid_xy.detach())
                        ahead = torso[:, None, :2] + points @ heading(torso_r)[:, :2, :2].mT
                        if details is not None:
                            details["preview_xy"] = ahead.detach()
                        queries = torch.cat((xy, ahead.detach()), 1)
                        heights_all, sources = self.surfaces.read(refs, queries)
                        z, source = heights_all[:, :98], sources[:, :98]
                        far = heights_all[:, 98:].detach()
                        visible = far.isfinite()
                        relative = (torso[:, 2:3].detach() - far - .5).clamp(-1, 1)
                        preview = torch.cat((relative.masked_fill(~visible, 0.), visible.float()), 1)
                        if self.m9_v2:
                            # Fixed templates have zero offsets, including the ablation.
                            dx = (points[..., 5:20, 0] - self.preview[5:20, 0]) / .27
                            preview = torch.cat((preview, dx.expand(len(preview), -1)), 1)
                z = z.detach()
                torso_z = torso[:, 2:3]
                if self.scan_grad not in ("height", "both"):
                    torso_z = torso_z.detach()
                raw = (torso_z - z - 0.5).nan_to_num(nan=1.0)
                # Explicitly exclude both clipping boundaries from the Jacobian.
                heights = torch.where(raw.abs() < 1, raw, raw.detach()).reshape(
                    -1, 2, 49
                )
                scan = torch.cat((centers, heights), -1).clamp(-1, 1)
                if self.mark_unknown:
                    scan = torch.cat(
                        (
                            scan[..., :2],
                            scan[..., 2:].masked_fill(
                                ~z.isfinite().reshape(-1, 2, 49), 2.0
                            ),
                        ),
                        -1,
                    )
                if self.representation != "H":
                    valid = z.isfinite()
                    scan = torch.cat((scan, valid.view(-1, 2, 49).float()), -1)
                    if self.representation == "HVA":
                        if source is None:
                            age = torch.zeros_like(z)
                        else:
                            if ages is None:
                                raise ValueError("HVA requires the exposure clock")
                            age = ages.gather(1, source.long().clamp_min(0)).float() / (DEPTH_AGE + 1)
                            age = age.masked_fill(~valid, 0.)
                        scan = torch.cat((scan, age.view(-1, 2, 49)), -1)
                if details is not None:
                    details.update(
                        cells=cells, centers=centers, xy=xy, z=z, source=source
                    )
                counts = z.isfinite().sum(1)
                features = scan.flatten(1)
                if self.preview is not None:
                    features = torch.cat((features, preview), 1)
                return features, counts if per_row else counts.sum()
            if self.fpm_online:
                # Project root-frame (x, y, 0) into the horizontal query frame.
                centers = (centers @ rotations[:, :2, :2].mT) @ yaw
            delta = torch.where(self.fpm_active, centers - self.nominal, 0.0)
            right, left = delta[:, 1], delta[:, 0]
            offsets = torch.stack(
                (right, right, torch.zeros_like(left), left, left), dim=1
            )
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
        return features, size[:, 0] if per_row else size.sum()

    def query(
        self,
        state,
        refs,
        command=None,
        *,
        physical=False,
        ages=None,
        offset=0,
        terminal=False,
        before_event=None,
        details=None,
    ):
        features, counts = self.features(
            state, refs, command, per_row=True, details=details, ages=ages
        )
        total = len(features) * self.probes
        valid = counts.sum()
        group = "physical" if physical else "terminal" if terminal else "imagined"
        bucket = self.coverage[self.groups.index(group)]
        bucket[0].add_(valid)
        bucket[1].add_(total)
        if group == "imagined":
            if offset == 0:
                self.coverage[2, 0].add_(valid)
                self.coverage[2, 1].add_(total)
            if before_event is not None:
                self.coverage[3, 0].add_((counts * before_event).sum())
                self.coverage[3, 1].add_(before_event.sum() * self.probes)
        return features

    @torch.no_grad()
    def observe(self, raw, steps, episodes, tick, *, details=None, capture_pose=None, expose=None, command=None):
        if capture_pose is not None and self.archive_size != DEPTH_AGE + 1:
            raise ValueError("Camera pose overrides require replay-free evaluation")
        self.generation += 1
        state = unpack(raw)
        if self.truth_map is not None:
            return self.query(state, None, command, physical=True, details=details)
        position, rotation = state[:2] if capture_pose is None else capture_pose
        scheduled = steps % EXPOSURE_STEPS == 0
        if expose is not None:
            if self.archive_size != DEPTH_AGE + 1:
                raise ValueError("Exposure suppression is evaluation-only")
            scheduled &= expose
        exposed = scheduled.nonzero().flatten()
        self.sequence[exposed] += 1
        slots = (exposed * self.capacity + self.sequence[exposed] % self.capacity).int()
        self.surfaces.write(slots, position[exposed], rotation[exposed], keys=self.camera_keys(exposed, tick))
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
        if details is not None:
            details["stamps"] = self.slot_ticks[refs].masked_fill(~valid, -1)
        return self.query(
            state,
            refs.masked_fill(~valid, -1).contiguous(),
            command, physical=True,
            ages=tick-self.slot_ticks[refs] if self.representation == "HVA" else None,
            details=details,
        )

    @torch.no_grad()
    def branch(self, replay, batch, *, pending_steps=0):
        if self.collection_pending and self.truth_map is None:
            raise RuntimeError("Prepare the camera prefix before starting collection")
        if pending_steps < 0:
            raise ValueError("Negative pending step count")
        self.generation += 1
        starts = batch["start"]
        if self.truth_map is not None:
            empty = starts[:, None][:, :0]
            return GpuImaginedDepth(self, empty, empty, starts, starts, None, empty)
        rows = batch["env"]
        slots = starts % replay.capacity
        episodes = replay.data["episode"][slots, rows]
        steps = replay.data["step"][slots, rows]
        snapshot = replay.data.get("terrain_observation")
        recorded = None if snapshot is None else snapshot[slots, rows]
        if len(rows) > self.branch_shape[0]:
            raise ValueError("Actor batch is larger than the depth scratch capacity")
        scratch = self.live_slots + torch.arange(
            len(rows) * self.branch_shape[1], device=self.device, dtype=torch.int32
        ).reshape(len(rows), self.branch_shape[1])
        # The exposure clock restarts at episode step zero, not at the
        # beginning of replay. An absent required pose is data loss, not blindness.
        age = steps[:, None] % EXPOSURE_STEPS + EXPOSURE_STEPS * self.lag
        expected = (age <= steps[:, None]) & (age <= DEPTH_AGE)
        stamps = (starts[:, None] - age).masked_fill(~expected, -1)
        cols = stamps % self.archive_size
        archived = (self.ticks[rows[:, None], cols] == stamps) & (
            self.episodes[rows[:, None], cols] == episodes[:, None]
        )
        lost = expected & ~archived
        if lost.any():
            self.missing_history += int(lost.sum())
            b, k = lost.nonzero()[0]
            raise RuntimeError(
                f"Missing causal exposure env={int(rows[b])} episode={int(episodes[b])} "
                f"tick={int(stamps[b, k])} start={int(starts[b])}"
            )
        refs = self.slot_at[rows[:, None], cols]
        hit = (self.slot_ticks[refs] == stamps) & (
            self.slot_episodes[refs] == episodes[:, None]
        )
        # At most one exposure per tick, including episode resets. Rebuild
        # vulnerable slots into branch-private scratch before the writer starts.
        # Every other live slot remains immutable until this batch is consumed.
        vulnerable = torch.zeros_like(hit)
        if pending_steps:
            next_slot = self.sequence[rows, None] + 1
            vulnerable = (refs.long() - next_slot) % self.capacity < pending_steps
            self.protected_exposures += int((expected & hit & vulnerable).sum())
        which, column = (expected & (~hit | vulnerable)).nonzero(as_tuple=True)
        self.cache_requests += int(expected.sum())
        self.cache_misses += int((expected & ~hit).sum())
        if len(which):
            # Each sensor owns one immutable atlas and calibration. The checked
            # archive cell uniquely identifies an exposure during this rollout.
            keys = rows[which] * self.archive_size + cols[which, column]
            unique, inverse = torch.unique(keys, return_inverse=True)
            row_ids, col_ids = unique // self.archive_size, unique % self.archive_size
            replacements = scratch[:, :WINDOW].reshape(-1)[: len(unique)]
            self.surfaces.write(
                replacements,
                self.position_at[row_ids, col_ids],
                self.rotation_at[row_ids, col_ids],
                keys=self.camera_keys(row_ids, self.ticks[row_ids, col_ids]),
            )
            self.rebuilt_exposures += len(unique)
            refs[which, column] = replacements[inverse]
        refs.masked_fill_(~expected, -1)
        return GpuImaginedDepth(
            self, refs, stamps, starts, steps, recorded, scratch[:, WINDOW:], rows
        )

    def metrics(self):
        stats = {}
        for name, (valid, total) in zip(
            self.groups, self.coverage.tolist(), strict=True
        ):
            stats[f"depth_{name}_queries"] = total // self.probes
            stats[f"depth_{name}_valid_fraction"] = valid / total if total else None
        return dict(
            **stats,
            depth_missing_history=self.missing_history,
            depth_cache_requests=self.cache_requests,
            depth_cache_misses=self.cache_misses,
            depth_protected_references=self.protected_exposures,
            depth_cache_hit_fraction=1 - self.cache_misses / self.cache_requests
            if self.cache_requests
            else None,
            depth_exposures_physical=self.physical_exposures,
            depth_exposures_imagined=self.imagined_exposures,
            depth_exposures_rebuilt=self.rebuilt_exposures,
            depth_replayed_start_matches=self.paired_starts,
            depth_valid_fraction=int(self.coverage[:2, 0].sum())
            / max(1, int(self.coverage[:2, 1].sum())),
        )


class GpuImaginedDepth:
    def __init__(self, sensor, refs, stamps, starts, steps, recorded, scratch, rows=None):
        self.sensor = sensor
        self.generation = sensor.generation
        self.refs = refs
        self.stamps = stamps
        self.start = starts
        self.steps = steps
        self.rows = rows
        self.recorded = recorded
        self.scratch = scratch
        self.offset = 0

    def __call__(
        self, state, command=None, *, terminal=False, before_event=None, details=None
    ):
        if self.generation != self.sensor.generation:
            raise RuntimeError(
                "Expired depth branch: collection or another batch reused its slots"
            )
        if self.sensor.truth_map is not None:
            observation = self.sensor.query(
                state,
                None,
                command,
                offset=self.offset,
                terminal=terminal,
                before_event=before_event,
                details=details,
            )
            self.offset += 1
            return observation
        now = self.start + self.offset
        if self.offset and self.sensor.refresh_imagination:
            exposed = (
                ((self.steps + self.offset) % EXPOSURE_STEPS == 0).nonzero().flatten()
            )
            slots = self.scratch[exposed, (self.offset - 1) // EXPOSURE_STEPS]
            self.sensor.surfaces.write(
                slots.contiguous(), state[0][exposed], state[1][exposed],
                keys=None if self.rows is None else self.sensor.camera_keys(self.rows[exposed], now[exposed])
            )
            self.refs[exposed] = torch.cat((slots[:, None], self.refs[exposed, :-1]), 1)
            self.stamps[exposed] = torch.cat(
                (now[exposed, None], self.stamps[exposed, :-1]), 1
            )
            self.sensor.imagined_exposures += len(exposed)
        refs = self.refs.masked_fill(self.stamps < (now - DEPTH_AGE)[:, None], -1)
        if details is not None:
            details["stamps"] = self.stamps.masked_fill(refs < 0, -1).clone()
        observation = self.sensor.query(
            state,
            refs.contiguous(),
            command,
            ages=now[:, None]-self.stamps if self.sensor.representation == "HVA" else None,
            offset=self.offset,
            terminal=terminal,
            before_event=before_event,
            details=details,
        )
        if (
            self.offset == 0
            and self.recorded is not None
            and not self.sensor.fpm_online
        ):
            torch.testing.assert_close(observation, self.recorded, rtol=0, atol=0)
            self.sensor.paired_starts += len(observation)
        self.offset += 1
        return observation


class FixedImaginedDepth:
    """Keep exposure scheduling on device so a captured rollout has a fixed shape."""

    def __init__(self, sensor, refs, stamps, starts, steps, scratch, rows=None):
        self.sensor = sensor
        self.generation = sensor.generation
        self.refs, self.stamps = refs, stamps
        self.rows = rows
        self.start, self.steps, self.scratch = starts, steps, scratch
        self.offset = 0
        self.exposures = starts.new_zeros(())

    def __call__(
        self, state, command=None, *, terminal=False, before_event=None, details=None
    ):
        if self.generation != self.sensor.generation:
            raise RuntimeError(
                "Expired depth branch: collection or another batch reused its slots"
            )
        if self.sensor.truth_map is not None:
            scan = self.sensor.query(
                state,
                None,
                command,
                offset=self.offset,
                terminal=terminal,
                before_event=before_event,
                details=details,
            )
            self.offset += 1
            return scan
        now = self.start + self.offset
        if self.offset and self.sensor.refresh_imagination:
            active = (self.steps + self.offset) % EXPOSURE_STEPS == 0
            slots = self.scratch[:, (self.offset - 1) // EXPOSURE_STEPS].contiguous()
            self.sensor.surfaces.write_masked(slots, state[0], state[1], active,
                                              keys=self.sensor.camera_keys(self.rows, now))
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
        if details is not None:
            details["stamps"] = self.stamps.masked_fill(refs < 0, -1).clone()
        features = self.sensor.query(
            state,
            refs,
            command,
            ages=now[:, None]-self.stamps if self.sensor.representation == "HVA" else None,
            offset=self.offset,
            terminal=terminal,
            before_event=before_event,
            details=details,
        )
        self.offset += 1
        return features
