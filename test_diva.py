"""CPU checks for the DIVA paths used by the OFT adapter."""
import unittest

import torch

from diva_core import DIVA, budget_loss, latent_scale


class TestDIVA(unittest.TestCase):
    def test_grounding_and_gradients(self):
        torch.manual_seed(42)
        model = DIVA(16)
        v = torch.randn(2, 8, 16, requires_grad=True)
        t = torch.randn(2, 3, 16, requires_grad=True)
        mask = torch.tensor([[True, False, True], [False, True, True]])
        inputs, alpha, weights = model(v, t, language_text_pool_mask=mask, patches_per_image=4)
        self.assertEqual(alpha.shape, (2, 8, 1))
        torch.testing.assert_close(inputs, alpha * v)
        scores = torch.nn.functional.cosine_similarity(t[:, :, None], v[:, None], dim=-1)
        local = ((scores / 0.1).softmax(-1) * scores).sum(-1)
        expected = ((local - scores.mean(-1)) / 0.05).masked_fill(~mask, -torch.inf).softmax(-1)
        torch.testing.assert_close(weights, expected)
        loss = (inputs * latent_scale(alpha)).square().mean() + 0.01 * budget_loss(alpha, 4)
        loss.backward()
        for tensor in (v, t, model.gate_out.weight):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_threshold(self):
        anchors = torch.tensor([0., 0.2, 0.3, 0.9])
        torch.testing.assert_close(latent_scale(anchors), torch.tensor([0.5, 0.6, 1., 1.]))

    def test_view_budget(self):
        anchors = torch.tensor([0.2, 0.2, 0.6, 0.6]).view(1, 4, 1)
        torch.testing.assert_close(budget_loss(anchors, 2), torch.tensor(0.04))
        with self.assertRaises(ValueError):
            budget_loss(anchors, 3)


if __name__ == "__main__":
    unittest.main()
