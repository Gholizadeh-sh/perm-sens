import numpy as np
import torch

from present_perm.models import InvariantMLP
from present_perm.published_nd.chen2022 import (
    Chen2022MultiPairCNN,
    evaluate_all_row_permutations,
    generate_chen2022_present_split,
)


def test_chen_present_generator_shape_and_determinism():
    X1, y1 = generate_chen2022_present_split(n_groups=12, rounds=2, k=4, seed=123)
    X2, y2 = generate_chen2022_present_split(n_groups=12, rounds=2, k=4, seed=123)
    assert X1.shape == (12, 4, 128)
    assert y1.shape == (12,)
    assert set(np.unique(y1)) == {0, 1}
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)


def test_chen_model_forward_and_pair_order_axis():
    model = Chen2022MultiPairCNN(k=4)
    model.eval()
    x = torch.zeros(5, 4, 128)
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (5,)


def test_invariant_audit_is_exact_up_to_float_noise():
    rng = np.random.default_rng(9)
    X = rng.integers(0, 2, size=(32, 4, 128), dtype=np.uint8)
    y = np.array([0, 1] * 16, dtype=np.uint8)
    torch.manual_seed(7)
    model = InvariantMLP(k=4, block_bits=128)
    result = evaluate_all_row_permutations(model, X, y, batch_size=16)
    assert result["num_permutations"] == 24
    assert result["max_flip_rate_vs_canonical"] == 0.0
    assert result["auc_range"] < 1e-6
    assert result["max_per_sample_probability_range"] < 1e-6


def test_audit_reports_accuracy_metrics():
    rng = np.random.default_rng(17)
    X = rng.integers(0, 2, size=(32, 4, 128), dtype=np.uint8)
    y = np.array([0, 1] * 16, dtype=np.uint8)
    torch.manual_seed(3)
    model = InvariantMLP(k=4, block_bits=128)
    result = evaluate_all_row_permutations(model, X, y, batch_size=16)
    for key in ("canonical_accuracy", "worst_accuracy", "accuracy_range", "permutation_averaged_accuracy"):
        assert key in result
