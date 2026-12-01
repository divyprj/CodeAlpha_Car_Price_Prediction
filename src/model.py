import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def load_data(file_path=None):
    """Loads the Car Price dataset and performs basic feature engineering."""
    if file_path is None:
        # Resolve path relative to repository root
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, "data", "car data.csv")
        
    df = pd.read_csv(file_path)
    
    # Calculate vehicle age based on the current year (2026)
    # The dataset typically spans up to 2018, so vehicle age is a strong predictor.
    df['Age'] = 2026 - df['Year']
    
    # Drop columns that are not useful for direct regression
    # Car_Name has high cardinality and is less generalizable for basic regression
    if 'Car_Name' in df.columns:
        df = df.drop('Car_Name', axis=1)
        
    # Drop the original Year column as we have the Age column now
    if 'Year' in df.columns:
        df = df.drop('Year', axis=1)
        
    return df

def train_model(df, model_type, hyperparams, test_size=0.2, random_state=42):
    """
    Trains a regression model on the Car Price dataset.
    
    Parameters:
    - df: DataFrame containing features and target 'Selling_Price'
    - model_type: str, type of regressor
    - hyperparams: dict, hyperparameters for the model
    - test_size: float, proportion of dataset for testing
    - random_state: int, random seed
    
    Returns:
    - pipeline: trained scikit-learn Pipeline
    - metrics: dict, r2, mae, mse, rmse
    - X_test: DataFrame, test features
    - y_test: Series, test target
    - y_pred: ndarray, predicted targets
    """
    X = df.drop('Selling_Price', axis=1)
    y = df['Selling_Price']
    
    # Identify numerical and categorical features
    numerical_features = ['Present_Price', 'Kms_Driven', 'Age', 'Owner']
    categorical_features = ['Fuel_Type', 'Seller_Type', 'Transmission']
    
    # Split train and test data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Define preprocessing pipeline
    # Using StandardScaler for numerical features and OneHotEncoder for categorical ones
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Initialize the selected model
    if model_type == "Random Forest":
        regressor = RandomForestRegressor(
            n_estimators=hyperparams.get("n_estimators", 100),
            max_depth=hyperparams.get("max_depth", None),
            random_state=random_state
        )
    elif model_type == "Gradient Boosting":
        regressor = GradientBoostingRegressor(
            n_estimators=hyperparams.get("n_estimators", 100),
            learning_rate=hyperparams.get("learning_rate", 0.1),
            max_depth=hyperparams.get("max_depth", 3),
            random_state=random_state
        )
    elif model_type == "Linear Regression":
        regressor = LinearRegression()
    elif model_type == "Ridge Regression":
        regressor = Ridge(
            alpha=hyperparams.get("alpha", 1.0)
        )
    elif model_type == "Decision Tree":
        regressor = DecisionTreeRegressor(
            max_depth=hyperparams.get("max_depth", None),
            random_state=random_state
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    # Combine preprocessing and model into a single Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', regressor)
    ])
    
    # Fit the pipeline
    pipeline.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = pipeline.predict(X_test)
    
    # Calculate regression metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    metrics = {
        "r2_score": r2,
        "mae": mae,
        "mse": mse,
        "rmse": rmse
    }
    
    return pipeline, metrics, X_test, y_test, y_pred
