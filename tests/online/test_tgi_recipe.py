from types import SimpleNamespace

import torch

from research_a.online.curriculum import CourseCurriculum
from research_a.online.terrain_course import course_specs
from scripts.online.train_terrain_wm import likelihood_ratio


def test_likelihood_ratio_uses_advantage_and_preceding_survival():
    logp = torch.zeros(2, 2, requires_grad=True)
    targets = torch.tensor([[3., 1.], [2., 0.]])
    values = torch.ones(3, 2, requires_grad=True)
    survival = torch.tensor([[0., .5], [1., 1.]], requires_grad=True)
    result = likelihood_ratio(list(logp), targets, list(values), list(survival))
    result.backward()
    advantage = (targets - targets.mean()) / (targets.std() + 1e-6)
    torch.testing.assert_close(logp.grad, advantage * torch.tensor([[1., 1.], [0., .5]]) / 4)
    assert values.grad is None and survival.grad is None


def test_sampler_group_prior_and_simultaneous_outcomes():
    atlas = SimpleNamespace(specs=course_specs("train", [0, 4], 1))
    sampler = CourseCurriculum(atlas, "cpu")
    outcomes = torch.arange(21) >= 10
    sampler.record(torch.zeros(21, dtype=torch.long), outcomes)
    assert sampler.count[0] == 21 and sampler.outcomes[0].sum() == 11
    probs = sampler.probabilities()
    group_mass = torch.zeros_like(sampler.prior).index_add_(0, sampler.groups, probs)
    torch.testing.assert_close(group_mass, sampler.prior)
    assert probs[0] > probs[1]
