# Architectural Documentation

This document describes the high-level architecture, design decisions, and machine learning pipelines of the Used Car Price Prediction portal.

---

## 🏗️ Core Architecture Overview

The system is split into two primary layers:
1.  **Machine Learning Pipeline (`model.py`)**: Data ingestion, cleaning, feature engineering, pipeline fitting, evaluation, and prediction inference.
2.  **Web Presentation Layer (`app.py`)**: Streamlit-based interactive web frontend for user input, data dashboard visualization, and hyperparameter tuning control.

---

## 📈 Preprocessing & Machine Learning Pipeline

```mermaid
graph TD
    A[Raw CSV Data] --> B[load_data Function]
    B --> C[Compute Vehicle Age]
    B --> D[Drop Car_Name & Year]
    E[X, y Split] --> F[StandardScaler for Numerical]
    E --> G[OneHotEncoder for Categorical]
    F --> H[ColumnTransformer]
    G --> H
    H --> I[Pipeline Object]
    I --> J[Trained Regressor Model]
```

### Preprocessing Logic
*   **Feature Engineering**: The model extracts `Age` (computed as `2026 - Year`) to capture the car's depreciation rate, as absolute years have high variance.
*   **ColumnTransformer**:
    *   **Numerical Scaling**: `Present_Price`, `Kms_Driven`, `Age`, and `Owner` are scaled using `StandardScaler` to ensure zero mean and unit variance. This prevents features with large absolute values (like mileage) from dominating distance metrics or weight optimization.
    *   **One-Hot Encoding**: `Fuel_Type`, `Seller_Type`, and `Transmission` are encoded via `OneHotEncoder(handle_unknown='ignore')` to ensure safety during unseen user input.

### Custom Regression Fitting (No Statsmodels)
To keep the package dependencies lightweight and cross-platform stable on Windows, regression trendlines are fitted manually using NumPy's polynomial evaluation (`np.polyfit` and `np.polyval` with degree 1). This delivers clean OLS trendlines on Plotly scatter charts with zero startup compilation time.
