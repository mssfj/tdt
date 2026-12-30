# E170 CPU gate

Protocol fixed in 39e1d14b26b99935f482282f24c2c4feded97170. Run from this folder with Python 3.12, NumPy 2.3.5, torch 2.9.1 CPU and torchvision 0.24.1. The nine pinned E169 done.json hash maps are in digests.json. The original data remains in the sibling E169-selection-20261230/results directory.

For the activity check run the sibling E169 restore.py and provide the uncompressed train-images-idx3-ubyte at ../tdt_mnist/data/MNIST/raw/. No labels are needed. Counts are per transition out of P256. The saved active shortlist order differed in two units, so active1 is excluded by design. The active rates themselves were not saved by E169.

Verify the archived CPU draws and loss records with `python test_cpu.py`. To rerun without replacing artifacts, use a fresh sibling folder at repository root.

```bash
mkdir ../e170-replay
cp cpu.py digests.json PROTOCOL.md ../e170-replay/
cd ../e170-replay
python cpu.py
```

draws.json.gz expands to the exact freeze.json hash. Each row contains zero-based transition IDs. loss.json uses the same order. gate.json totals are sums in thousandths. mixed denotes deduplication in ascending original ID order within the saved random shortlist, not a new random sample. It was a diagnostic control and cannot advance to GPU confirmation. No GPU step is enabled.
