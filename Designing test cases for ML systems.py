#Step 1: Set up the environment
#!pip install pytest
#!Pip install ipytest

import ipytest
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
import numpy as np

# Load the dataset
iris = load_iris()
X, y = iris.data, iris.target

# Set up the model
model = DecisionTreeClassifier()
model.fit(X, y)

# Plausible feature ranges learned from the training data, used for input validation.
# A raw DecisionTreeClassifier does NOT validate ranges or missing values on its own,
# so we wrap predict() to enforce the contract the tests expect.
FEATURE_MIN = X.min(axis=0)
FEATURE_MAX = X.max(axis=0)


def safe_predict(input_data):
    """Validate input before delegating to model.predict().

    Raises ValueError for missing values (None/NaN) or values far outside the
    range observed during training.
    """
    arr = np.asarray(input_data, dtype=float)  # None becomes NaN here

    if np.isnan(arr).any():
        raise ValueError("Input contains missing values (NaN/None).")

    # Allow a generous margin around the observed range before rejecting as extreme.
    lower = FEATURE_MIN - 5 * (FEATURE_MAX - FEATURE_MIN)
    upper = FEATURE_MAX + 5 * (FEATURE_MAX - FEATURE_MIN)
    if (arr < lower).any() or (arr > upper).any():
        raise ValueError("Input contains extreme values outside the expected range.")

    return model.predict(arr)

#Step 2: Define test cases for typical scenarios
def test_typical_case():
    input_data = np.array([[4.5, 2.3, 1.3, 0.3]])  # Example input for a flower classification model
    expected_output = 0  # Expected output for typical case (Setosa class index)
    result = safe_predict(input_data)[0]
    assert result == expected_output, f"Expected {expected_output}, but got {result}"

#Step 3: Design test cases for edge scenarios
def test_edge_case_extreme_values():
    input_data = np.array([[1000, 1000, 1000, 1000]])  # Extreme values for flower classification
    with pytest.raises(ValueError):
        safe_predict(input_data)  # The model wrapper should raise a ValueError for extreme inputs

#Step 4: Create error-handling test cases
def test_error_handling_missing_values():
    input_data = np.array([[None, None, None, None]])  # Missing values in input
    with pytest.raises(ValueError):
        safe_predict(input_data)  # The model wrapper should raise a ValueError for missing inputs

#Step 5: Automate test case execution
# Run tests using ipytest
ipytest.run('-v')

#Step 6: Evaluate the effectiveness of your test cases


