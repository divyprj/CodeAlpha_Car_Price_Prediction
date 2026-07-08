# 🚗 Car Price Prediction with Machine Learning

[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-blue.svg)](#)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-orange.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](#)
[![CodeAlpha](https://img.shields.io/badge/Internship-CodeAlpha-purple.svg)](#)

Welcome to the **Car Price Prediction Portal**! This is a premium machine learning web application built to predict the resale value of used cars using the Vehicle Dataset from Cardekho. The application features interactive exploratory data analysis, real-time hyperparameter tuning, model performance evaluation, and instant single-vehicle price predictions.

---

## 🏷️ GitHub Repository Details

If you are uploading this project to GitHub, use the following details:

*   **Repository Name**: `CodeAlpha_Car_Price_Prediction`
*   **Description**: 🚗 Used Car Price Prediction Dashboard built with Streamlit and Scikit-Learn to train regression models dynamically, visualize market depreciation, and run interactive predictions.
*   **Repository Topics / Tags**: `machine-learning`, `regression`, `streamlit`, `python`, `data-science`, `random-forest`, `gradient-boosting`, `data-analysis`, `codealpha`

---

## 🚀 Features

*   **⚡ Real-Time Price Predictor**:
    *   Input key vehicle details (Year, Present Ex-Showroom Price, Kilometers Driven, Fuel Type, Seller Type, Transmission, and Previous Owners).
    *   Instantly calculates the predicted selling price, value depreciation, and price retention ratio.
    *   Displays a dynamic visual gauge chart comparing the predicted price against the showroom value.

*   **📊 Exploratory Data Analysis (EDA)**:
    *   Dataset statistics snapshots.
    *   Interactive Plotly scatter plots showcasing the relationship between Showroom Price and Selling Price.
    *   Bar charts representing average selling prices across Fuel Types.
    *   Scatter plots displaying value depreciation over the vehicle's age.
    *   Box plots indicating the price impact of Seller Type and Transmission choices.

*   **⚙️ Model Trainer & Evaluation Lab**:
    *   Supports 5 regression algorithms:
        *   **Random Forest**
        *   **Gradient Boosting**
        *   **Linear Regression**
        *   **Ridge Regression**
        *   **Decision Tree**
    *   Interactive hyperparameter tuning sliders (number of estimators, max depth, learning rate, regularization alpha).
    *   Displays key performance metrics: R-squared score ($R^2$), Mean Absolute Error (MAE), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).
    *   Visualizes actual vs. predicted prices and residual error distributions.
    *   **🏆 Benchmarking**: Train and compare all 5 algorithms dynamically in a single click.

---

## 📁 Directory Structure

```
Car Price Prediction with Machine Learning/
├── car data.csv          # Used car dataset
├── requirements.txt      # Python dependencies list
├── download_data.py      # Automated dataset downloader
├── install.bat           # Automated environment installer script
├── run.bat               # Dashboard launcher script
├── uninstall.bat         # Dependency cleanup script
├── model.py              # ML preprocessing and training pipelines
├── app.py                # Streamlit UI, EDA, and user prediction logic
└── README.md             # Project documentation
```

---

## 🛠️ Setup & Execution

This application requires Python 3.8+ installed on your system.

### Quick Start (Windows)
1.  **Install Dependencies**: Double-click `install.bat`. This installs all packages from `requirements.txt` and automatically downloads the dataset.
2.  **Launch the Application**: Double-click `run.bat`. The web application will launch, and your default web browser should open the portal at `http://localhost:8501`.
3.  **Clean Up**: If you wish to remove the installed dependencies, double-click `uninstall.bat`.

### Manual CLI Setup
1.  Navigate to the project directory:
    ```bash
    cd "Car Price Prediction with Machine Learning"
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Download the dataset:
    ```bash
    python download_data.py
    ```
4.  Run the Streamlit application:
    ```bash
    streamlit run app.py
    ```

---
Created as part of the **CodeAlpha** Internship Project.
