import itertools
import unittest

import torch

from present_perm.models import InvariantMLP, build_model


class InvariantMLPTest(unittest.TestCase):
    def test_output_shape(self):
        model = InvariantMLP(k=4, block_bits=64)
        output = model(torch.zeros(7, 4, 64))
        self.assertEqual(tuple(output.shape), (7,))

    def test_all_row_permutations_have_same_output(self):
        torch.manual_seed(123)
        model = InvariantMLP(k=4, block_bits=8, row_embedding_dim=16)
        model.eval()
        x = torch.randn(5, 4, 8)
        with torch.inference_mode():
            reference = model(x)
            for order in itertools.permutations(range(4)):
                candidate = model(x[:, order, :])
                self.assertTrue(torch.allclose(reference, candidate, atol=1e-6, rtol=1e-6))

    def test_build_model_alias(self):
        model = build_model("invariant_mlp", k=4, block_bits=64)
        self.assertIsInstance(model, InvariantMLP)


if __name__ == "__main__":
    unittest.main()
