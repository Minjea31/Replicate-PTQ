"""Keep repeatable activation correlations and round in the token space."""

import torch

from .grid import Grid, gptq


def off_diagonal_energy(rows):
    """Squared off-diagonal Gram energy by feature, without making the Gram."""
    d = rows.square().sum(0)
    return ((rows * ((rows @ rows.T) @ rows)).sum(0) - d.square()).clamp_min(0)


def reliability(activations, folds):
    """Replicate signal and pooled noise estimates from equal sequence folds."""
    z = activations.float()
    if len(z) % folds or folds < 2:
        raise ValueError("Use equally sized sequence folds")
    z = z / z.square().mean(0).clamp_min(1e-8).sqrt()
    pooled = off_diagonal_energy(z / len(z) ** 0.5)
    average = torch.stack(
        [off_diagonal_energy(fold / len(fold) ** 0.5) for fold in z.chunk(folds)]
    ).mean(0)
    signal = ((folds * pooled - average) / (folds - 1)).clamp_min(0)
    noise = ((average - pooled) / (folds - 1)).clamp_min(0)
    return signal, noise


def curvature_factors(activations, folds, mode, damp=0.01):
    """H = diag(D) + Z^T Z, preserving the observed Gram diagonal before damping."""
    x = activations.float() / len(activations) ** 0.5
    diag = x.square().sum(0)
    if mode in ("global", "feature"):
        signal, noise = reliability(activations, folds)
        if mode == "global":
            signal, noise = signal.sum(), noise.sum()
        keep = signal / (signal + noise).clamp_min(1e-12)
    elif mode.startswith("fixed"):
        keep = torch.full_like(diag, float(mode[5:]) / 100)
    elif mode == "uniform":
        keep = torch.full_like(diag, 0.8)
    elif mode == "dual":
        keep = torch.ones_like(diag)
    else:
        raise ValueError(f"Unknown curvature: {mode}")
    floor = (damp * diag.mean()).clamp_min(1e-8)
    diagonal = diag * (1 - keep) + floor
    return x * keep.sqrt(), diagonal, float(keep.mean())


def inverse_upper(matrix):
    return torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(matrix)), upper=True
    )


def dual_blocks(z, diagonal, group):
    """Schur complement for each block using the future columns only."""
    if group < 1 or z.shape[1] % group:
        raise ValueError("Only complete column groups are supported")
    blocks = []
    suffix = torch.eye(z.shape[0], device=z.device, dtype=z.dtype)
    normalized = z / diagonal
    for start in range(z.shape[1] - group, -1, -group):
        active = slice(start, start + group)
        local = z[:, active]
        left = torch.cholesky_solve(local.contiguous(), torch.linalg.cholesky(suffix))
        schur = local.T @ left
        schur = (schur + schur.T) * 0.5
        schur.diagonal().add_(diagonal[active])
        blocks.append((left, inverse_upper(schur)))
        suffix.addmm_(local, normalized[:, active].T)
        suffix = (suffix + suffix.T) * 0.5
    return blocks[::-1], normalized


def round_dual(weight, grid, z, blocks, normalized, solver=gptq):
    """Round each group with the same suffix optimum as dense GPTQ."""
    result = torch.empty_like(grid.codes)
    accum = weight.new_zeros((weight.shape[0], z.shape[0]), dtype=z.dtype)
    for index, (projection, inverse_factor) in enumerate(blocks):
        cols = slice(index * grid.group, (index + 1) * grid.group)
        work = weight[:, cols].float() + accum @ normalized[:, cols]
        local = Grid(grid.codes[:, cols], grid.scales[:, index : index + 1], grid.group)
        quant = solver(work, inverse_factor, local)
        result[:, cols] = quant.codes
        if index + 1 < len(blocks):
            accum.addmm_(work - quant.weight(work.dtype), projection.T)
    return Grid(result, grid.scales, grid.group)
