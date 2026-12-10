from pathlib import Path
import numpy as np

DATA_DIR = Path("datasets_pilot")

for path in sorted(DATA_DIR.glob("*.npz")):
    data = np.load(path, allow_pickle=True)

    X = data["X"]
    y = data["y"]

    print("=" * 80)
    print(path.name)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("labels:", np.bincount(y))
    print("cipher:", data["cipher"][0])
    print("repr:", data["representation"][0])
    print("rounds:", data["rounds"][0])
    print("k:", data["k"][0])
    print("used_budget:", data["used_budget"][0])
    print("encryptions_per_sample:", data["encryptions_per_sample"][0])
    print("bit_order:", data["bit_order"][0])

    assert X.dtype == np.uint8
    assert y.dtype == np.uint8
    assert X.shape[0] == y.shape[0]
    assert set(np.unique(X)).issubset({0, 1})
    assert set(np.unique(y)).issubset({0, 1})
