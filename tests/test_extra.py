"""CPU checks. From repository root run python -m unittest tests.test_extra."""

import unittest
import torch
from rptq.extra_ptq import signed, affine
from rptq.grid import rtn
from rptq.replicate_curvature import curvature_factors


class ExtraTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(419)
        torch.set_num_threads(1)
        self.w = torch.randn(8, 256).half()
        self.x = torch.randn(128, 256)

    def test_original_grid(self):
        a, b = signed(self.w, 4), rtn(self.w)
        self.assertTrue(torch.equal(a.codes, b.codes))
        self.assertTrue(torch.equal(a.scales, b.scales))

    def test_bounds(self):
        for bits in (3, 4):
            g = signed(self.w, bits)
            self.assertEqual(g.codes.min().item(), -(1 << (bits - 1)))
            self.assertEqual(g.codes.max().item(), (1 << (bits - 1)) - 1)
            self.assertTrue(torch.isfinite(g.weight()).all())

    def test_fixed_metric(self):
        z, d, _ = curvature_factors(self.x, 4, "fixed40")
        h = self.x.T @ self.x / len(self.x)
        expected = (
            0.4 * h
            + 0.6 * torch.diag(h.diag())
            + 0.01 * h.diag().mean() * torch.eye(256)
        )
        torch.testing.assert_close(z.T @ z + torch.diag(d), expected)

    def test_shift(self):
        for bits in (3, 4):
            limit = 2 ** (bits - 1)
            w = self.w.float()
            s = torch.rand_like(w) + 1e-4
            offset = torch.randn_like(w)
            q = ((w + offset) / s).round().clamp(0, 2 * limit - 1)
            torch.testing.assert_close(
                w - (s * q - offset), (w + offset - limit * s) - s * (q - limit)
            )

    def test_affine_excludes_solver(self):
        for bits in (3, 4):
            w = torch.zeros_like(self.w)
            out = affine(w, self.x, bits, None, "dash")
            self.assertTrue(torch.equal(out, w))

    def test_centered_codes(self):
        def nearest(w, f, g):
            code = (
                (w.unflatten(1, (-1, 128)) / g.scales.float()[..., None])
                .round()
                .clamp(-4, 3)
            )
            g.codes = code.flatten(1).char()
            return g

        ref = affine(self.w, self.x, 3, None, "dash")
        out = affine(self.w, self.x, 3, nearest, "affine10")
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
