import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Resolve module path for src/ folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import load_data, train_model

# Page configuration
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium dark theme styling targeting modern Streamlit elements
st.markdown("""
<style>
    /* Hide Streamlit header (top white bar) and footer */
    [data-testid="stHeader"] {
        display: none !important;
    }
    footer {
        visibility: hidden !important;
    }

    /* Global app styling */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    
    /* Headings styling */
    h1, h2, h3, h4, h5, h6 {
        color: #f3f4f6 !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    
    /* Input and slider label styling */
    label, [data-testid="stWidgetLabel"] {
        color: #9ca3af !important;
        font-weight: 500 !important;
    }
    
    /* Active values inside inputs */
    [data-testid="stThumbValue"] {
        color: #60a5fa !important;
    }
    
    /* Form input box styling */
    input, select, textarea,
    [data-baseweb="input"] input,
    [data-baseweb="select"] div,
    .stSelectbox div[data-baseweb="select"] span,
    .stNumberInput input {
        color: #f3f4f6 !important;
        background-color: #1f2937 !important;
        border-color: rgba(156, 163, 175, 0.2) !important;
    }
    
    /* Dropdown popover menu styling */
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: #1f2937 !important;
    }
    ul[role="listbox"] li {
        color: #e5e7eb !important;
    }
    ul[role="listbox"] li:hover {
        background-color: #374151 !important;
    }
    
    /* Premium button styling */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
        color: #ffffff !important;
        border: none !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.6rem 1.8rem !important;
        border-radius: 12px !important;
        transition: all 0.2s ease-in-out !important;
        width: 100%;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4) !important;
    }
    
    /* Card/Container styling */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 39, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        backdrop-filter: blur(12px) !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2) !important;
    }
    
    /* Styling metrics cards */
    [data-testid="stMetricValue"] {
        color: #60a5fa !important;
        font-weight: 800 !important;
    }
    
    /* Custom banner styling */
    .dashboard-header {
        background: linear-gradient(135deg, #1e3a8a, #4c1d95);
        padding: 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    }
    .dashboard-header h1 {
        margin: 0;
        font-size: 2.5rem;
        background: linear-gradient(to right, #60a5fa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .dashboard-header p {
        color: #9ca3af;
        margin-top: 0.5rem;
        margin-bottom: 0;
        font-size: 1.1rem;
    }
    
    /* Custom metric display */
    .metric-card {
        background: rgba(31, 41, 55, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data safely
@st.cache_data
def get_data(file_path):
    if not os.path.exists(file_path):
        return None
    return load_data(file_path)

# Resolve path relative to repository root
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(base_dir, "data", "car data.csv")
df_raw = get_data(CSV_PATH)

# If dataset doesn't exist, show helper screen
if df_raw is None:
    st.markdown("""
    <div class='dashboard-header'>
        <h1>🚗 Car Price Prediction Dashboard</h1>
        <p>A machine learning tool for predicting the resale value of used cars.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.error("⚠️ The dataset `car data.csv` was not found in the `data/` directory!")
    st.info("💡 Running the setup will automatically download the dataset.")
    
    if st.button("Download Dataset & Setup Project Now"):
        with st.spinner("Downloading dataset..."):
            from download_data import download_dataset
            success = download_dataset()
            if success:
                st.success("🎉 Dataset successfully downloaded! Please refresh the page.")
                st.rerun()
            else:
                st.error("❌ Failed to download dataset. Please check your internet connection or run `install.bat`.")
    st.stop()

# Sidebar Navigation
st.sidebar.markdown("<h2 style='text-align: center;'>🚗 Navigation</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Choose a Page",
    ["Predict Price", "Exploratory Data Analysis", "Model Trainer & Metrics"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("<h2>⚙️ Model Config</h2>", unsafe_allow_html=True)

# Model Type Selection
model_choice = st.sidebar.selectbox(
    "Regression Model",
    ["Random Forest", "Gradient Boosting", "Linear Regression", "Ridge Regression", "Decision Tree"]
)

# Dynamic Hyperparameter Tuning UI
hyperparams = {}
if model_choice == "Random Forest":
    hyperparams["n_estimators"] = st.sidebar.slider("Number of Trees", 10, 300, 100, 10)
    max_depth_val = st.sidebar.slider("Max Depth", 2, 20, 10)
    hyperparams["max_depth"] = max_depth_val
elif model_choice == "Gradient Boosting":
    hyperparams["n_estimators"] = st.sidebar.slider("Number of Boosting Stages", 10, 300, 100, 10)
    hyperparams["learning_rate"] = st.sidebar.slider("Learning Rate", 0.01, 0.5, 0.1, 0.01)
    hyperparams["max_depth"] = st.sidebar.slider("Max Depth", 1, 10, 3)
elif model_choice == "Ridge Regression":
    hyperparams["alpha"] = st.sidebar.slider("Alpha (Regularization Strength)", 0.1, 20.0, 1.0, 0.1)
elif model_choice == "Decision Tree":
    hyperparams["max_depth"] = st.sidebar.slider("Max Depth", 2, 20, 8)

# Cache training for speed
@st.cache_resource
def train_selected_model(model_type, hyperparams_tuple):
    # Convert hyperparams back to dict since tuple was needed for caching
    h_dict = dict(hyperparams_tuple)
    # Reload fresh data
    df = load_data(CSV_PATH)
    pipeline, metrics, X_test, y_test, y_pred = train_model(
        df, model_type, h_dict, test_size=0.2, random_state=42
    )
    return pipeline, metrics, X_test, y_test, y_pred

# Convert hyperparams to tuple of items so it is hashable for caching
hyperparams_tuple = tuple(sorted(hyperparams.items()))
pipeline, metrics, X_test, y_test, y_pred = train_selected_model(model_choice, hyperparams_tuple)

# ----------------- PAGE 1: PREDICT PRICE -----------------
if page == "Predict Price":
    st.markdown("""
    <div class='dashboard-header'>
        <h1>🚗 Used Car Price Predictor</h1>
        <p>Enter the vehicle features below to predict its market selling price.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_input, col_pred = st.columns([3, 2], gap="large")
    
    with col_input:
        st.markdown("### 📝 Enter Car Details")
        
        # Two columns for input fields
        col_f1, col_f2 = st.columns(2)
        
        with col_f1:
            year = st.slider("Year of Manufacture", 2003, 2026, 2016)
            present_price = st.number_input("Ex-Showroom Price (in Lakhs INR)", min_value=0.1, max_value=100.0, value=7.5, step=0.1, help="Original price of the car when new")
            kms_driven = st.number_input("Kilometers Driven", min_value=100, max_value=1000000, value=25000, step=1000)
            owner = st.selectbox("Previous Owners", [0, 1, 3], index=0)
            
        with col_f2:
            fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"], index=0)
            seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"], index=0)
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"], index=0)
            
        # Display computed age
        age = 2026 - year
        st.markdown(f"**Calculated Car Age:** `{age} years` (Current year: 2026)")
        
    with col_pred:
        st.markdown("### 💰 Prediction Result")
        
        # Build DataFrame for single instance prediction
        input_data = pd.DataFrame({
            'Present_Price': [present_price],
            'Kms_Driven': [kms_driven],
            'Owner': [owner],
            'Fuel_Type': [fuel_type],
            'Seller_Type': [seller_type],
            'Transmission': [transmission],
            'Age': [age]
        })
        
        # Predict price
        pred_val = pipeline.predict(input_data)[0]
        # Selling price cannot be negative
        predicted_price = max(0.01, pred_val)
        
        # Calculate depreciation
        loss = max(0.0, present_price - predicted_price)
        dep_percent = (loss / present_price) * 100
        
        # Pretty visual card
        st.markdown(f"""
        <div style="background: rgba(30, 41, 59, 0.7); padding: 2rem; border-radius: 16px; border: 1px solid rgba(59, 130, 246, 0.1); text-align: center;">
            <p style="color: #9ca3af; font-size: 1.1rem; margin-bottom: 0.5rem;">Estimated Selling Price</p>
            <h1 style="color: #60a5fa; font-size: 3rem; margin: 0;">₹ {predicted_price:.2f} Lakhs</h1>
            <p style="color: #10b981; font-size: 1rem; margin-top: 0.5rem;">Based on <b>{model_choice}</b> model</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("#### 📉 Value Depreciation Breakdown")
        
        # Mini metrics for loss & percentage
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.metric(
                label="Estimated Depreciation Value",
                value=f"₹ {loss:.2f} Lakhs",
                delta=f"-{dep_percent:.1f}%",
                delta_color="inverse"
            )
        with c_m2:
            retained_val = present_price - loss
            st.metric(
                label="Retained Value Ratio",
                value=f"{(retained_val / present_price) * 100:.1f}%",
                delta=f"₹ {retained_val:.2f} Lakhs"
            )
            
        # Gauge chart to show price retention
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = predicted_price,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Price retention compared to ex-showroom (₹ Lakhs)", 'font': {'size': 14, 'color': '#9ca3af'}},
            gauge = {
                'axis': {'range': [0, present_price], 'tickwidth': 1, 'tickcolor': "#9ca3af"},
                'bar': {'color': "#3b82f6"},
                'bgcolor': "#1f2937",
                'borderwidth': 2,
                'bordercolor': "#374151",
                'steps': [
                    {'range': [0, present_price * 0.4], 'color': '#ef4444'},
                    {'range': [present_price * 0.4, present_price * 0.7], 'color': '#f59e0b'},
                    {'range': [present_price * 0.7, present_price], 'color': '#10b981'}
                ],
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#e2e8f0"},
            height=220,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 2: EXPLORATORY DATA ANALYSIS -----------------
elif page == "Exploratory Data Analysis":
    st.markdown("""
    <div class='dashboard-header'>
        <h1>📊 Exploratory Data Analysis</h1>
        <p>Interactive visualizations showcasing features that influence car pricing.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Grid metrics cards
    st.markdown("### 📈 Dataset Snapshot")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class="metric-card">
            <span style="color: #9ca3af; font-size: 0.9rem;">Total Cars Available</span>
            <h2 style="color: #60a5fa; margin: 0.2rem 0;">301</h2>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <span style="color: #9ca3af; font-size: 0.9rem;">Avg. Selling Price</span>
            <h2 style="color: #10b981; margin: 0.2rem 0;">₹ {df_raw['Selling_Price'].mean():.2f} Lakhs</h2>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <span style="color: #9ca3af; font-size: 0.9rem;">Avg. Ex-Showroom Price</span>
            <h2 style="color: #8b5cf6; margin: 0.2rem 0;">₹ {df_raw['Present_Price'].mean():.2f} Lakhs</h2>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <span style="color: #9ca3af; font-size: 0.9rem;">Avg. Kilometers Driven</span>
            <h2 style="color: #f59e0b; margin: 0.2rem 0;">{df_raw['Kms_Driven'].mean():,.0f} km</h2>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Tabs for different plots
    tab_dist, tab_corr, tab_cat = st.columns(3)
    
    # Col 1: Scatter plot
    with tab_dist:
        st.markdown("#### 🔍 Present vs Selling Price")
        fig_scatter = px.scatter(
            df_raw,
            x="Present_Price",
            y="Selling_Price",
            color="Transmission",
            hover_name="Car_Name" if "Car_Name" in df_raw.columns else None,
            labels={"Present_Price": "Ex-Showroom Price (Lakhs)", "Selling_Price": "Selling Price (Lakhs)"},
            template="plotly_dark"
        )
        fig_scatter.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(17, 24, 39, 0.4)',
            height=350,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    # Col 2: Fuel Type distribution
    with tab_corr:
        st.markdown("#### ⚡ Price by Fuel Type")
        avg_price_fuel = df_raw.groupby('Fuel_Type')['Selling_Price'].mean().reset_index()
        fig_fuel = px.bar(
            avg_price_fuel,
            x="Fuel_Type",
            y="Selling_Price",
            color="Fuel_Type",
            labels={"Selling_Price": "Avg. Selling Price (Lakhs)"},
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_fuel.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(17, 24, 39, 0.4)',
            showlegend=False,
            height=350,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_fuel, use_container_width=True)
        
    # Col 3: Age vs Selling Price
    with tab_cat:
        st.markdown("#### 📉 Depreciation over Car Age")
        fig_age = px.scatter(
            df_raw,
            x="Age",
            y="Selling_Price",
            labels={"Age": "Age of Vehicle (years)", "Selling_Price": "Selling Price (Lakhs)"},
            template="plotly_dark"
        )
        if len(df_raw) > 1:
            x_vals = df_raw["Age"].values
            y_vals = df_raw["Selling_Price"].values
            coefs = np.polyfit(x_vals, y_vals, 1)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            y_line = np.polyval(coefs, x_line)
            fig_age.add_trace(go.Scatter(
                x=x_line,
                y=y_line,
                mode='lines',
                name='Trendline',
                line=dict(color='#ef4444', width=2)
            ))
        fig_age.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(17, 24, 39, 0.4)',
            height=350,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_age, use_container_width=True)

    # Secondary row of plots
    col_sub1, col_sub2 = st.columns(2)
    with col_sub1:
        st.markdown("#### 🏷️ Transmission & Seller Type Impact")
        fig_box = px.box(
            df_raw,
            x="Seller_Type",
            y="Selling_Price",
            color="Transmission",
            labels={"Selling_Price": "Selling Price (Lakhs)"},
            template="plotly_dark"
        )
        fig_box.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(17, 24, 39, 0.4)',
            height=300,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
    with col_sub2:
        st.markdown("#### 📂 Dataset Table Preview")
        st.dataframe(
            df_raw.head(15),
            use_container_width=True,
            height=280
        )

# ----------------- PAGE 3: MODEL TRAINER & METRICS -----------------
elif page == "Model Trainer & Metrics":
    st.markdown("""
    <div class='dashboard-header'>
        <h1>⚙️ Model Evaluation & Performance</h1>
        <p>Inspect model prediction errors, residuals, and compare multiple machine learning algorithms.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Score Cards
    st.markdown(f"### 🎯 Metrics for {model_choice}")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(label="R² Score (Accuracy Variance Explained)", value=f"{metrics['r2_score']:.4f}")
    with c2:
        st.metric(label="Mean Absolute Error (MAE)", value=f"₹ {metrics['mae']:.3f} Lakhs")
    with c3:
        st.metric(label="Root Mean Squared Error (RMSE)", value=f"₹ {metrics['rmse']:.3f} Lakhs")
    with c4:
        st.metric(label="Mean Squared Error (MSE)", value=f"{metrics['mse']:.3f}")
        
    st.markdown("---")
    
    # Graphs
    g_col1, g_col2 = st.columns(2)
    
    with g_col1:
        st.markdown("#### 📉 Actual vs Predicted Selling Prices")
        # Build prediction dataframe for plotting
        eval_df = pd.DataFrame({
            'Actual': y_test,
            'Predicted': y_pred
        })
        
        fig_eval = px.scatter(
            eval_df,
            x="Actual",
            y="Predicted",
            labels={"Actual": "Actual Price (Lakhs)", "Predicted": "Predicted Price (Lakhs)"},
            template="plotly_dark"
        )
        # Add a manual trendline for Actual vs Predicted
        if len(eval_df) > 1:
            x_vals = eval_df["Actual"].values
            y_vals = eval_df["Predicted"].values
            coefs = np.polyfit(x_vals, y_vals, 1)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
            y_line = np.polyval(coefs, x_line)
            fig_eval.add_trace(go.Scatter(
                x=x_line,
                y=y_line,
                mode='lines',
                name='OLS Fit',
                line=dict(color='#8b5cf6', width=2)
            ))
        # Add diagonal line
        max_val = max(eval_df['Actual'].max(), eval_df['Predicted'].max())
        fig_eval.add_trace(go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode='lines',
            name='Ideal Prediction (y = x)',
            line=dict(color='white', dash='dash')
        ))
        fig_eval.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(17, 24, 39, 0.4)',
            height=380,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_eval, use_container_width=True)
        
    with g_col2:
        st.markdown("#### 📈 Residuals Distribution")
        eval_df['Residuals'] = eval_df['Actual'] - eval_df['Predicted']
        
        fig_res = px.histogram(
            eval_df,
            x="Residuals",
            nbins=30,
            labels={"Residuals": "Residual (Actual - Predicted)"},
            template="plotly_dark"
        )
        fig_res.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(17, 24, 39, 0.4)',
            height=380,
            margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_res, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🏆 Compare All Models")
    
    if st.button("Run Benchmark Comparison"):
        with st.spinner("Training and benchmarking all models..."):
            models_to_test = {
                "Random Forest": {},
                "Gradient Boosting": {},
                "Linear Regression": {},
                "Ridge Regression": {},
                "Decision Tree": {}
            }
            
            comp_data = []
            df_comp = load_data(CSV_PATH)
            
            for m_name in models_to_test:
                _, m_metrics, _, _, _ = train_model(
                    df_comp, m_name, models_to_test[m_name], test_size=0.2, random_state=42
                )
                comp_data.append({
                    "Model": m_name,
                    "R² Score": m_metrics['r2_score'],
                    "MAE (Lakhs)": m_metrics['mae'],
                    "RMSE (Lakhs)": m_metrics['rmse']
                })
                
            comp_df = pd.DataFrame(comp_data)
            
            # Show a nice plotly bar chart of R2
            fig_comp_r2 = px.bar(
                comp_df,
                x="Model",
                y="R² Score",
                color="Model",
                text=comp_df["R² Score"].apply(lambda x: f"{x:.3f}"),
                title="Model Comparison (R² Score - Higher is Better)",
                template="plotly_dark"
            )
            fig_comp_r2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(17, 24, 39, 0.4)',
                showlegend=False,
                height=350
            )
            st.plotly_chart(fig_comp_r2, use_container_width=True)
            
            # Show the table
            st.dataframe(comp_df.sort_values(by="R² Score", ascending=False), use_container_width=True)
