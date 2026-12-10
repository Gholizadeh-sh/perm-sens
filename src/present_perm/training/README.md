# Training module

The canonical baseline trainer provides:

- deterministic model/data-loader seeds;
- explicit train, validation, and test split loading;
- `BCEWithLogitsLoss` and Adam optimization;
- checkpoint selection by validation ROC-AUC (not the test set);
- early stopping;
- canonical test evaluation after loading the best validation checkpoint;
- JSON and CSV history/summary files containing the model, data, seed, and metrics.
