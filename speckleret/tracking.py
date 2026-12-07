"""Bookkeeping shared by the iterative solvers: sampled histories and per-image bests."""
import torch


class History:
    """Per-image diagnostics sampled at iteration 0, every ``every`` iterations, and the last one."""

    def __init__(self, every):
        self.every = every
        self.iterations = []
        self.values = {}

    def due(self, iteration, last=False):
        """Whether ``iteration`` should be recorded (never twice)."""
        if self.iterations and self.iterations[-1] == iteration:
            return False
        return last or iteration % self.every == 0

    def add(self, iteration, values):
        """Record a dict of [N, C] tensors."""
        self.iterations.append(iteration)
        for key, value in values.items():
            self.values.setdefault(key, []).append(value.detach())

    def as_dict(self):
        """``iteration`` [T] and one [T, N, C] tensor per recorded quantity."""
        return {'iteration': torch.tensor(self.iterations),
                **{key: torch.stack(values) for key, values in self.values.items()}}


class BestPerImage:
    """Keeps, independently for every image and channel, the field with the lowest score."""

    def __init__(self):
        self.field = self.score = self.iteration = None

    def update(self, field, score, iteration):
        """Offer a field [N, C, H, W] with its score [N, C]; ``iteration`` labels it."""
        if self.field is None:
            self.field, self.score = field.clone(), score.clone()
            self.iteration = torch.full_like(score, iteration, dtype=torch.long)
            return
        better = score < self.score
        self.field = torch.where(better[..., None, None], field, self.field)
        self.score = torch.where(better, score, self.score)
        self.iteration = torch.where(better, iteration, self.iteration)
