"""Replay the fixed-shape Critic regression and gradient clipping on CUDA."""

import torch
from torch import nn


def critic_gradient(critic, features, labels, ids):
    critic.zero_grad(set_to_none=True)
    loss = (critic(features[ids]).squeeze(-1) - labels[ids]).square().mean()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
    return loss, norm.isfinite()


class CriticGraph:
    """One graph per minibatch shape. The optimizer and live LR stay outside."""

    def __init__(self, features, labels):
        self.features = torch.empty_like(features)
        self.labels = torch.empty_like(labels)
        self.ids = torch.empty(len(labels) // 4, device=labels.device, dtype=torch.long)
        self.stream = torch.cuda.Stream(device=labels.device)
        self.graph = None

    def update(self, critic, optimizer, features, labels, epochs):
        self.features.copy_(features)
        self.labels.copy_(labels)
        for _ in range(epochs):
            order = torch.randperm(len(labels), device=labels.device)
            for part, ids in enumerate(order.chunk(4)):
                self.ids.copy_(ids)
                if self.graph is None:
                    # Warm up with real steps. Capture records but does not execute
                    # the third step. Replay it exactly once, as on subsequent steps.
                    inputs = critic, self.features, self.labels, self.ids
                    current = torch.cuda.current_stream(labels.device)
                    self.stream.wait_stream(current)
                    with torch.cuda.stream(self.stream):
                        if part < 2:
                            loss, finite = critic_gradient(*inputs)
                        else:
                            self.graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(self.graph, stream=self.stream):
                                self.outputs = critic_gradient(*inputs)
                    current.wait_stream(self.stream)
                if self.graph is not None:
                    self.graph.replay()
                    loss, finite = self.outputs
                # Retain the fail-before-step behavior of error_if_nonfinite=True.
                if not finite:
                    raise FloatingPointError("Nonfinite Critic gradient")
                optimizer.step()
        return loss
