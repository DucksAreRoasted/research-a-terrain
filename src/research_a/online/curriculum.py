"""Success-guided sampling over course tile, spawn quadrant and travel heading."""
import torch

from research_a.terrains.geometry import KINDS


class CourseCurriculum:
    def __init__(self, atlas, device):
        specs = [spec for _, spec in atlas.specs]
        groups = torch.tensor([KINDS.index(s.kind) for s in specs], device=device)
        self.groups = groups.repeat_interleave(16)
        # Preserve variant identity when linking a cell to the next easier level.
        previous = [-1] * len(specs)
        for kind in KINDS:
            by_level = {}
            for i, spec in enumerate(specs):
                if spec.kind == kind:
                    by_level.setdefault(spec.difficulty, []).append(i)
            prior = []
            for level in sorted(by_level):
                cells = by_level[level]
                for j, cell in enumerate(cells):
                    if prior:
                        previous[cell] = prior[j % len(prior)]
                prior = cells
        prev = torch.tensor(previous, device=device)[:, None]
        self.prev = torch.where(prev < 0, -1, 16 * prev + torch.arange(16, device=device)).flatten()
        self.levels = len({s.difficulty for s in specs})
        self.outcomes = torch.zeros(len(self.groups), 16, device=device)
        self.count = torch.zeros_like(self.groups)
        self.prior = self.outcomes.new_tensor([.6 if k == "stepping_stones" else .4/(len(KINDS)-1) for k in KINDS])

    def probabilities(self):
        p = self.outcomes.sum(1) / self.count.clamp(1, 16)
        for _ in range(self.levels - 1):
            p = torch.maximum(p, torch.where(self.prev >= 0, .25*p[self.prev.clamp_min(0)], 0.))
        w = (((p+1e-8)**4 * (1-p+1e-8)).clamp_min(1e-8) + 1e-8).sqrt()
        norm = torch.zeros_like(self.prior).index_add_(0, self.groups, w)
        return w * (self.prior / norm.clamp_min(1e-12))[self.groups]

    def record(self, config, success):
        # Stable last-16 semantics even when >16 episodes finish in the same cell.
        ids, order = config.sort(stable=True)
        pos = torch.arange(len(ids), device=ids.device)
        first = torch.full_like(self.count, len(ids)).scatter_reduce_(0, ids, pos, "amin")
        totals = torch.zeros_like(self.count).index_add_(0, ids, torch.ones_like(ids))
        seq = pos - first[ids]
        keep = seq >= totals[ids] - 16
        slots = (self.count[ids] + seq) % 16
        self.outcomes[ids[keep], slots[keep]] = success[order[keep]].float()
        self.count += totals


class DirectedCurriculum:
    """Balance families, reserve easy practice, and advance on complete crossings."""

    def __init__(self, atlas, device):
        specs = [s for _, s in atlas.specs]
        kinds = sorted({s.kind for s in specs})
        levels = {k: sorted({s.difficulty for s in specs if s.kind == k}) for k in kinds}
        self.group = torch.tensor([kinds.index(s.kind) for s in specs], device=device)
        self.level = torch.tensor([levels[s.kind].index(s.difficulty) for s in specs], device=device)
        self.maximum = torch.tensor([len(levels[k])-1 for k in kinds], device=device)
        self.current = torch.zeros_like(self.maximum)
        self.count = torch.zeros_like(self.current)
        self.outcomes = torch.zeros_like(self.current)

    def probabilities(self):
        def balanced(mask):
            n = torch.zeros_like(self.current).index_add_(0, self.group, mask.long())
            return mask.float() / n[self.group].clamp_min(1) / len(n)

        return .2 * balanced(self.level == 0) + .8 * balanced(self.level == self.current[self.group])

    def record(self, tile, success):
        group = self.group[tile]
        eligible = self.level[tile] == self.current[group]
        self.count.index_add_(0, group, eligible.long())
        self.outcomes.index_add_(0, group, (success & eligible).long())
        ready = self.count >= 32
        delta = (5*self.outcomes >= 4*self.count).long() - (5*self.outcomes < 2*self.count).long()
        self.current.copy_(torch.minimum((self.current + ready*delta).clamp_min(0), self.maximum))
        self.count.masked_fill_(ready, 0)
        self.outcomes.masked_fill_(ready, 0)
