import os
import sys
import pytest
import pandas as pd
from sklearn.pipeline import Pipeline

# Resolve module paths for src/
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, "src"))

from model import load_data, train_model

def test_load_data():
    """Verify that load_data loads the dataset and engineer age column."""
    df = load_data()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    
    # Check that Car_Name and Year are dropped
    assert "Car_Name" not in df.columns
    assert "Year" not in df.columns
    
    # Check that engineered features exist
    assert "Age" in df.columns
    assert "Selling_Price" in df.columns
    
    # Verify expected column list
    expected_cols = {'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner', 'Age', 'Selling_Price'}
    assert expected_cols.issubset(set(df.columns))

@pytest.mark.parametrize("model_type", [
    "Random Forest",
    "Gradient Boosting",
    "Linear Regression",
    "Ridge Regression",
    "Decision Tree"
])
def test_train_model(model_type):
    """Verify that all supported regression models train successfully and return metrics."""
    df = load_data()
    pipeline, metrics, X_test, y_test, y_pred = train_model(df, model_type, {})
    
    # Assert return types
    assert isinstance(pipeline, Pipeline)
    assert isinstance(metrics, dict)
    assert isinstance(X_test, pd.DataFrame)
    
    # Check metrics structure
    assert "r2_score" in metrics
    assert "mae" in metrics
    assert "rmse" in metrics
    
    # Ensure prediction dimension matches test targets
    assert len(y_pred) == len(y_test)
