"""Group scales, integer codes and reference GPTQ rounding."""

from dataclasses import dataclass

import torch


@dataclass
class Grid:
    codes: torch.Tensor
    scales: torch.Tensor
    group: int

    def weight(self, dtype=torch.float16):
        return (
            (self.codes.unflatten(1, (-1, self.group)) * self.scales.float()[..., None])
            .flatten(1)
            .to(dtype)
        )

    def pack(self):
        unsigned = (self.codes.int() + 8).to(torch.uint8)
        return unsigned[:, ::2] | (unsigned[:, 1::2] << 4), self.scales

    @property
    def nbytes(self):
        return self.codes.numel() // 2 + self.scales.numel() * 2


def rtn(weight, group=128):
    values = weight.float().unflatten(1, (-1, group))
    scale = torch.maximum(values.amax(-1) / 7, -values.amin(-1) / 8)
    scale = scale.clamp_min(2**-24).half()
    return Grid(
        (values / scale.float()[..., None]).round().clamp(-8, 7).flatten(1).char(),
        scale,
        group,
    )


def curvature(x, damp=0.01):
    h = x.float().T @ x.float()
    penalty = (h.diag().mean() * damp).clamp_min(1e-8)
    h.diagonal().add_(penalty)
    return torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True
    )


def gptq(weight, inverse_factor, grid):
    """Blocked GPTQ updates with fixed signed group scales and natural column order."""
    work = weight.float().clone()
    result = torch.empty_like(grid.codes)
    scales = grid.scales.float()
    width = work.shape[1]
    for start in range(0, width, grid.group):
        end = min(start + grid.group, width)
        factor = inverse_factor[start:end, start:end]
        local = work[:, start:end].clone()
        error = torch.empty_like(local)
        scale = scales[:, start // grid.group]
        for j in range(end - start):
            value = local[:, j]
            q = (value / scale).round().clamp(-8, 7)
            residual = (value - q * scale) / factor[j, j]
            result[:, start + j] = q
            error[:, j] = residual
            local[:, j + 1 :] -= residual[:, None] * factor[j, j + 1 :]
        if end < width:
            work[:, end:].addmm_(error, inverse_factor[start:end, end:], alpha=-1)
    return Grid(result, grid.scales, grid.group)
