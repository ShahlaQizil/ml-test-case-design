# ML Test Case Design

Designing and automating test cases for a machine learning classifier.

The script trains a `DecisionTreeClassifier` on the Iris dataset and wraps its
`predict()` in a `safe_predict()` function that validates inputs before
inference. A raw scikit-learn estimator does not check for missing values or
out-of-range features, so the wrapper enforces that contract and raises
`ValueError` when it is violated.

## What it covers

- **Typical case** — a normal Setosa-like sample returns the expected class.
- **Edge case** — extreme feature values are rejected.
- **Error handling** — missing values (`None`/`NaN`) are rejected.
- **Automation** — the tests run via `ipytest`.

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

The script uses `ipytest`, so it is intended to run inside a Jupyter/IPython
session:

```python
%run "Designing test cases for ML systems.py"
```

To run the same tests from a plain terminal instead, move the `test_*`
functions into a file whose name starts with `test_` and run:

```bash
pytest -v
```
