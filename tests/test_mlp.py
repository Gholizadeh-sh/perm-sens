import unittest

import torch

from present_perm.models import FlattenedMLP, count_trainable_parameters


class FlattenedMLPTest(unittest.TestCase):
    def test_output_shape(self):
        model = FlattenedMLP(k=4, block_bits=64, hidden_dims=(32, 16))
        output = model(torch.zeros(7, 4, 64))
        self.assertEqual(tuple(output.shape), (7,))
        self.assertGreater(count_trainable_parameters(model), 0)

    def test_invalid_input_shape_is_rejected(self):
        model = FlattenedMLP(k=4, block_bits=64, hidden_dims=(16,))
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 64, 4))

    def test_export_config_round_trip_values(self):
        model = FlattenedMLP(k=4, block_bits=64, hidden_dims=(32, 8), dropout=0.1)
        self.assertEqual(
            model.export_config(),
            {"k": 4, "block_bits": 64, "hidden_dims": [32, 8], "dropout": 0.1},
        )


if __name__ == "__main__":
    unittest.main()
