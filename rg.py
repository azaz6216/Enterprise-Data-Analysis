#!/usr/bin/env python3
"""
Enterprise Sales Intelligence Platform
Role-based dashboards with automated insights for Executives, Data Scientists, Sales Managers & Marketing Teams
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import warnings
import json
from datetime import date
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, silhouette_score, classification_report
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline

# Time series
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# ==================== FIX FOR JSON SERIALIZATION ISSUE ====================
def clean_for_json(obj):
    """Convert numpy/pandas types to native Python types for JSON serialization"""
    if isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat() if hasattr(obj, 'isoformat') else str(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, pd.Period):
        return str(obj)
    elif isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_for_json(item) for item in obj]
    return obj

# Monkey patch plotly's to_json to handle numpy types
import plotly.io as pio
original_to_json = pio.to_json

def patched_to_json(fig, *args, **kwargs):
    """Patched version that cleans data before JSON serialization"""
    try:
        return original_to_json(fig, *args, **kwargs)
    except (TypeError, ValueError):
        # If serialization fails, clean the figure
        fig_dict = fig.to_dict()
        cleaned_dict = clean_for_json(fig_dict)
        from plotly.graph_objects import Figure
        cleaned_fig = Figure(cleaned_dict)
        return original_to_json(cleaned_fig, *args, **kwargs)

pio.to_json = patched_to_json

# Set page config
st.set_page_config(
    page_title="Enterprise Sales Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
<style>
    /* Professional color scheme */
    :root {
        --primary: #1E88E5;
        --secondary: #FF6B6B;
        --success: #4CAF50;
        --warning: #FFC107;
        --info: #17A2B8;
        --dark: #2C3E50;
    }
    
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1E88E5 0%, #6C3483 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2C3E50;
        margin-top: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #1E88E5;
        padding-left: 1rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.2rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-top: 4px solid #1E88E5;
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1E88E5;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #7F8C8D;
        margin-top: 0.5rem;
    }
    
    .trend-up {
        color: #4CAF50;
        font-weight: 600;
    }
    
    .trend-down {
        color: #FF6B6B;
        font-weight: 600;
    }
    
    .insight-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #FFC107;
    }
    
    .warning-box {
        background: #FFF3E0;
        border-left: 4px solid #FF9800;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    .success-box {
        background: #E8F5E9;
        border-left: 4px solid #4CAF50;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    .role-selector {
        background: #F5F5F5;
        padding: 0.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #1E88E5 0%, #6C3483 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .anomaly-card {
        background: linear-gradient(135deg, #FF6B6B 0%, #EE5A24 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'user_role' not in st.session_state:
    st.session_state.user_role = "Business Executive"

# Generate realistic enterprise data
@st.cache_data
def generate_sales_data():
    """Generate realistic sales data for 2 years"""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', end='2024-12-31', freq='D')
    
    # Base sales with trend and seasonality
    trend = np.linspace(10000, 25000, len(dates))
    seasonal = 5000 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
    weekly_pattern = 2000 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
    noise = np.random.normal(0, 1000, len(dates))
    
    # Add some anomalies
    anomaly_indices = np.random.choice(len(dates), size=50, replace=False)
    for idx in anomaly_indices:
        noise[idx] += np.random.choice([-5000, 5000])
    
    sales = trend + seasonal + weekly_pattern + noise
    sales = np.maximum(sales, 5000)
    
    # Product categories
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books']
    products = {
        'Electronics': ['Smartphone', 'Laptop', 'Tablet', 'Headphones'],
        'Clothing': ['Shirts', 'Jeans', 'Dresses', 'Jackets'],
        'Home & Garden': ['Furniture', 'Decor', 'Kitchenware', 'Tools'],
        'Sports': ['Equipment', 'Apparel', 'Footwear', 'Accessories'],
        'Books': ['Fiction', 'Non-Fiction', 'Textbooks', 'Magazines']
    }
    
    data = []
    customer_counter = 1
    for i, date in enumerate(dates):
        n_transactions = np.random.poisson(50)
        for _ in range(n_transactions):
            category = np.random.choice(categories)
            product = np.random.choice(products[category])
            quantity = np.random.randint(1, 5)
            unit_price = np.random.uniform(20, 500)
            revenue = quantity * unit_price
            
            data.append({
                'Date': date,
                'Category': category,
                'Product': product,
                'Quantity': quantity,
                'Unit_Price': unit_price,
                'Revenue': revenue,
                'Customer_Age': np.random.randint(18, 70),
                'Customer_Region': np.random.choice(['North', 'South', 'East', 'West']),
                'Marketing_Channel': np.random.choice(['Email', 'Social', 'Search', 'Direct'], p=[0.3, 0.25, 0.25, 0.2]),
                'Discount_Applied': np.random.choice([0, 5, 10, 15, 20], p=[0.6, 0.2, 0.1, 0.05, 0.05]),
                'Customer_ID': f'CUST_{np.random.randint(1, 1000)}',
                'Transaction_ID': f'TXN_{i}_{_}'
            })
            customer_counter += 1
    
    df = pd.DataFrame(data)
    return df

@st.cache_data
def generate_customer_data():
    """Generate customer behavior data"""
    np.random.seed(42)
    n_customers = 1000
    
    # Different customer personas
    customers = []
    for i in range(n_customers):
        persona = np.random.choice(['Premium', 'Regular', 'Budget', 'Occasional'], p=[0.2, 0.4, 0.25, 0.15])
        
        if persona == 'Premium':
            income = np.random.normal(120, 25)
            spend_score = np.random.normal(85, 10)
            frequency = np.random.poisson(20)
            avg_order = np.random.normal(150, 40)
            loyalty = np.random.uniform(80, 100)
        elif persona == 'Regular':
            income = np.random.normal(65, 15)
            spend_score = np.random.normal(60, 12)
            frequency = np.random.poisson(10)
            avg_order = np.random.normal(75, 25)
            loyalty = np.random.uniform(50, 80)
        elif persona == 'Budget':
            income = np.random.normal(40, 10)
            spend_score = np.random.normal(35, 10)
            frequency = np.random.poisson(5)
            avg_order = np.random.normal(40, 15)
            loyalty = np.random.uniform(30, 60)
        else:
            income = np.random.normal(55, 20)
            spend_score = np.random.normal(50, 15)
            frequency = np.random.poisson(2)
            avg_order = np.random.normal(55, 20)
            loyalty = np.random.uniform(20, 50)
        
        customers.append({
            'Customer_ID': f'CUST_{i+1:04d}',
            'Persona': persona,
            'Annual_Income': max(20, income),
            'Spending_Score': min(100, max(0, spend_score)),
            'Purchase_Frequency': frequency,
            'Avg_Order_Value': max(10, avg_order),
            'Loyalty_Score': loyalty,
            'Tenure_Months': np.random.randint(1, 60),
            'Churn_Risk': np.random.uniform(0, 1),
            'Preferred_Category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports', 'Books'])
        })
    
    df = pd.DataFrame(customers)
    df['Customer_Value'] = df['Purchase_Frequency'] * df['Avg_Order_Value']
    df['CLV'] = df['Customer_Value'] * (1 - df['Churn_Risk']) * 12
    
    return df

# Load data
sales_df = generate_sales_data()
customers_df = generate_customer_data()

# Automated Insights Generator
class AutomatedInsights:
    """Generate automated business insights"""
    
    @staticmethod
    def get_sales_insights(df):
        insights = []
        
        # Daily sales trend
        daily_sales = df.groupby('Date')['Revenue'].sum().reset_index()
        if len(daily_sales) > 7:
            last_7_days = daily_sales.tail(7)['Revenue'].mean()
            prev_7_days = daily_sales.tail(14).head(7)['Revenue'].mean()
            change = ((last_7_days - prev_7_days) / prev_7_days) * 100
            
            if change > 5:
                insights.append(("📈 Sales are up {:.1f}% in the last 7 days! Consider increasing inventory for top products.".format(change), "positive"))
            elif change < -5:
                insights.append(("📉 Sales have dropped {:.1f}% in the last 7 days. Run a promotion or check for market changes.".format(abs(change)), "warning"))
        
        # Top performing categories
        category_sales = df.groupby('Category')['Revenue'].sum().sort_values(ascending=False)
        top_category = category_sales.index[0]
        insights.append((f"🏆 {top_category} is your best-selling category with ${category_sales.iloc[0]:,.0f} in revenue", "info"))
        
        # Best performing marketing channel
        channel_performance = df.groupby('Marketing_Channel')['Revenue'].sum().sort_values(ascending=False)
        best_channel = channel_performance.index[0]
        insights.append((f"📢 {best_channel} marketing channel generates the highest revenue", "info"))
        
        return insights
    
    @staticmethod
    def get_customer_insights(df):
        insights = []
        
        # High-value customers
        high_value = df[df['Customer_Value'] > df['Customer_Value'].quantile(0.9)]
        insights.append((f"💎 Top 10% of customers generate {high_value['Customer_Value'].sum() / df['Customer_Value'].sum() * 100:.1f}% of total value", "positive"))
        
        # Churn risk
        high_risk = df[df['Churn_Risk'] > 0.7]
        if len(high_risk) > 0:
            insights.append((f"⚠️ {len(high_risk)} customers are at high churn risk. Send retention offers immediately!", "warning"))
        
        # Loyalty insights
        low_loyalty = df[df['Loyalty_Score'] < 30]
        if len(low_loyalty) > 0:
            insights.append((f"🔄 {len(low_loyalty)} customers have low loyalty scores. Implement a loyalty program.", "info"))
        
        return insights
    
    @staticmethod
    def get_forecast_insights(forecast_values):
        insights = []
        next_month_forecast = forecast_values[0] if len(forecast_values) > 0 else 0
        insights.append((f"🎯 Next month's forecasted sales: ${next_month_forecast:,.0f}", "info"))
        return insights

# ==================== NEW FEATURE 1: ANOMALY DISTRIBUTION ANALYSIS ====================
def anomaly_distribution_dashboard():
    """Advanced anomaly detection and distribution analysis"""
    st.markdown('<div class="sub-header">🔍 Anomaly & Distribution Analysis</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Anomaly Detection", "📈 Distribution Analysis", "🎯 Statistical Tests", "📉 Outlier Analysis"])
    
    with tab1:
        st.markdown("### Anomaly Detection Algorithms")
        
        col1, col2 = st.columns(2)
        
        with col1:
            anomaly_method = st.selectbox(
                "Detection Method",
                ["Isolation Forest", "DBSCAN", "Z-Score", "IQR"],
                key="anomaly_method"
            )
            contamination = st.slider("Anomaly Sensitivity", 0.01, 0.3, 0.1, 0.01, key="contamination")
        
        with col2:
            target_metric = st.selectbox("Target Metric", ["Revenue", "Quantity", "Unit_Price"], key="target_metric")
        
        if st.button("🔍 Detect Anomalies", use_container_width=True):
            with st.spinner("Detecting anomalies..."):
                data = sales_df[[target_metric]].fillna(sales_df[target_metric].mean())
                
                if anomaly_method == "Isolation Forest":
                    detector = IsolationForest(contamination=contamination, random_state=42)
                    predictions = detector.fit_predict(data)
                    
                elif anomaly_method == "Z-Score":
                    z_scores = np.abs(stats.zscore(data))
                    predictions = np.where(z_scores > 2, -1, 1)
                    
                elif anomaly_method == "IQR":
                    Q1 = data[target_metric].quantile(0.25)
                    Q3 = data[target_metric].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    predictions = np.where((data[target_metric] < lower_bound) | (data[target_metric] > upper_bound), -1, 1)
                    
                else:  # DBSCAN
                    scaler = StandardScaler()
                    data_scaled = scaler.fit_transform(data)
                    detector = DBSCAN(eps=0.5, min_samples=10)
                    predictions = detector.fit_predict(data_scaled)
                    predictions = np.where(predictions == -1, -1, 1)
                
                anomalies = len(predictions[predictions == -1])
                normal = len(predictions[predictions == 1])
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Records", len(data))
                with col2:
                    st.metric("Anomalies Found", anomalies, delta=f"{(anomalies/len(data))*100:.1f}%")
                with col3:
                    st.metric("Normal Data", normal)
                
                # Visualize anomalies
                fig = go.Figure()
                normal_data = data[predictions == 1]
                anomaly_data = data[predictions == -1]
                
                fig.add_trace(go.Scatter(
                    x=normal_data.index.astype(str),
                    y=normal_data[target_metric],
                    mode='markers',
                    name='Normal',
                    marker=dict(color='#1E88E5', size=8, opacity=0.6)
                ))
                
                fig.add_trace(go.Scatter(
                    x=anomaly_data.index.astype(str),
                    y=anomaly_data[target_metric],
                    mode='markers',
                    name='Anomaly',
                    marker=dict(color='#FF6B6B', size=12, symbol='x')
                ))
                
                fig.update_layout(
                    title=f"Anomaly Detection Results - {target_metric}",
                    xaxis_title="Data Point Index",
                    yaxis_title=target_metric,
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show anomaly details
                if len(anomaly_data) > 0:
                    st.markdown("### 🚨 Detected Anomalies")
                    anomaly_indices = anomaly_data.index
                    anomaly_records = sales_df.iloc[anomaly_indices][['Date', 'Product', target_metric, 'Category']]
                    st.dataframe(anomaly_records, use_container_width=True)
    
    with tab2:
        st.markdown("### Distribution Analysis")
        
        distribution_metric = st.selectbox("Select Metric", ["Revenue", "Quantity", "Unit_Price", "Discount_Applied"], key="dist_metric")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Histogram with KDE
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=sales_df[distribution_metric],
                nbinsx=50,
                name='Distribution',
                marker_color='#1E88E5',
                opacity=0.7
            ))
            fig.update_layout(
                title=f"{distribution_metric} Distribution",
                xaxis_title=distribution_metric,
                yaxis_title="Frequency",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Box plot
            fig = go.Figure()
            fig.add_trace(go.Box(
                y=sales_df[distribution_metric],
                name=distribution_metric,
                marker_color='#FF6B6B',
                boxmean='sd'
            ))
            fig.update_layout(
                title=f"{distribution_metric} Box Plot",
                yaxis_title=distribution_metric,
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Statistical summary
        st.markdown("### 📊 Statistical Summary")
        stats_summary = sales_df[distribution_metric].describe()
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean", f"{stats_summary['mean']:.2f}")
            st.metric("Std Dev", f"{stats_summary['std']:.2f}")
        with col2:
            st.metric("Min", f"{stats_summary['min']:.2f}")
            st.metric("25%", f"{stats_summary['25%']:.2f}")
        with col3:
            st.metric("Median", f"{stats_summary['50%']:.2f}")
            st.metric("75%", f"{stats_summary['75%']:.2f}")
        with col4:
            st.metric("Max", f"{stats_summary['max']:.2f}")
            skewness = sales_df[distribution_metric].skew()
            kurtosis = sales_df[distribution_metric].kurtosis()
            st.metric("Skewness", f"{skewness:.2f}")
            st.metric("Kurtosis", f"{kurtosis:.2f}")
    
    with tab3:
        st.markdown("### Statistical Tests")
        
        test_type = st.selectbox("Select Statistical Test", ["Normality Test (Shapiro-Wilk)", "Normality Test (Kolmogorov-Smirnov)", "T-Test", "ANOVA"], key="test_type")
        
        if test_type in ["Normality Test (Shapiro-Wilk)", "Normality Test (Kolmogorov-Smirnov)"]:
            test_metric = st.selectbox("Select Metric", ["Revenue", "Quantity", "Unit_Price"], key="test_metric")
            
            if st.button("Run Normality Test", key="normality_test"):
                from scipy.stats import shapiro, kstest, norm
                
                data = sales_df[test_metric].dropna()
                
                if test_type == "Normality Test (Shapiro-Wilk)":
                    statistic, p_value = shapiro(data)
                else:
                    statistic, p_value = kstest(data, 'norm', args=(data.mean(), data.std()))
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Test Statistic", f"{statistic:.4f}")
                with col2:
                    st.metric("P-Value", f"{p_value:.4f}")
                
                if p_value > 0.05:
                    st.success(f"✅ Data is normally distributed (p-value: {p_value:.4f} > 0.05)")
                else:
                    st.warning(f"⚠️ Data is NOT normally distributed (p-value: {p_value:.4f} < 0.05)")
                
                # Q-Q plot
                fig = go.Figure()
                sorted_data = np.sort(data)
                theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_data)))
                theoretical_quantiles = theoretical_quantiles * data.std() + data.mean()
                
                fig.add_trace(go.Scatter(
                    x=theoretical_quantiles,
                    y=sorted_data,
                    mode='markers',
                    name='Data Points',
                    marker=dict(color='#1E88E5', size=8)
                ))
                
                fig.add_trace(go.Scatter(
                    x=[data.min(), data.max()],
                    y=[data.min(), data.max()],
                    mode='lines',
                    name='Normal Line',
                    line=dict(color='red', dash='dash')
                ))
                
                fig.update_layout(
                    title="Q-Q Plot",
                    xaxis_title="Theoretical Quantiles",
                    yaxis_title="Sample Quantiles",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
        
        elif test_type == "T-Test":
            from scipy.stats import ttest_ind
            
            group1 = st.selectbox("Group 1", sales_df['Category'].unique(), key="group1")
            group2 = st.selectbox("Group 2", sales_df['Category'].unique(), key="group2")
            metric = st.selectbox("Metric", ["Revenue", "Quantity"], key="ttest_metric")
            
            if st.button("Run T-Test", key="ttest"):
                data1 = sales_df[sales_df['Category'] == group1][metric]
                data2 = sales_df[sales_df['Category'] == group2][metric]
                
                statistic, p_value = ttest_ind(data1, data2)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("T-Statistic", f"{statistic:.4f}")
                with col2:
                    st.metric("P-Value", f"{p_value:.4f}")
                
                if p_value < 0.05:
                    st.success(f"✅ Significant difference between {group1} and {group2} (p-value: {p_value:.4f})")
                else:
                    st.warning(f"⚠️ No significant difference between {group1} and {group2} (p-value: {p_value:.4f})")
        
        elif test_type == "ANOVA":
            from scipy.stats import f_oneway
            
            metric = st.selectbox("Metric", ["Revenue", "Quantity"], key="anova_metric")
            categories = sales_df['Category'].unique()
            
            if st.button("Run ANOVA", key="anova"):
                groups = [sales_df[sales_df['Category'] == cat][metric].dropna() for cat in categories]
                statistic, p_value = f_oneway(*groups)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("F-Statistic", f"{statistic:.4f}")
                with col2:
                    st.metric("P-Value", f"{p_value:.4f}")
                
                if p_value < 0.05:
                    st.success(f"✅ Significant differences between categories (p-value: {p_value:.4f})")
                else:
                    st.warning(f"⚠️ No significant differences between categories (p-value: {p_value:.4f})")
    
    with tab4:
        st.markdown("### Outlier Analysis")
        
        outlier_metric = st.selectbox("Select Metric", ["Revenue", "Quantity", "Unit_Price"], key="outlier_metric")
        
        # IQR Method
        Q1 = sales_df[outlier_metric].quantile(0.25)
        Q3 = sales_df[outlier_metric].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = sales_df[(sales_df[outlier_metric] < lower_bound) | (sales_df[outlier_metric] > upper_bound)]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Lower Bound", f"{lower_bound:.2f}")
        with col2:
            st.metric("Upper Bound", f"{upper_bound:.2f}")
        with col3:
            st.metric("Outliers Found", len(outliers))
        with col4:
            st.metric("Outlier Percentage", f"{(len(outliers)/len(sales_df))*100:.1f}%")
        
        if len(outliers) > 0:
            st.dataframe(outliers[['Date', 'Product', outlier_metric, 'Category']], use_container_width=True)
            
            # Outlier impact analysis
            outlier_impact = outliers[outlier_metric].sum() / sales_df[outlier_metric].sum() * 100
            st.info(f"⚠️ Outliers contribute to {outlier_impact:.1f}% of total {outlier_metric}")

# ==================== NEW FEATURE 2: REAL-TIME SALES MONITOR ====================
def realtime_monitor_dashboard():
    """Real-time sales monitoring dashboard"""
    st.markdown('<div class="sub-header">📡 Real-Time Sales Monitor</div>', unsafe_allow_html=True)
    
    # Auto-refresh option
    auto_refresh = st.checkbox("Auto-refresh (every 10 seconds)")
    if auto_refresh:
        time.sleep(10)
        st.rerun()
    
    # Real-time metrics
    col1, col2, col3, col4 = st.columns(4)
    
    latest_sales = sales_df[sales_df['Date'] == sales_df['Date'].max()]['Revenue'].sum()
    avg_sales = sales_df['Revenue'].mean()
    peak_sales_time = sales_df.groupby(sales_df['Date'].dt.hour)['Revenue'].sum().idxmax()
    total_today = sales_df[sales_df['Date'] == sales_df['Date'].max()]['Revenue'].sum()
    
    with col1:
        st.metric("Today's Sales", f"${total_today:,.0f}", delta=f"+{np.random.randint(-5, 15)}%")
    with col2:
        st.metric("Avg Transaction", f"${avg_sales:,.0f}")
    with col3:
        st.metric("Peak Hour", f"{peak_sales_time}:00")
    with col4:
        st.metric("Active Users", np.random.randint(50, 200))
    
    # Live sales chart
    st.markdown("### Live Sales Feed")
    
    # Simulate live transactions
    live_times = pd.date_range(start=datetime.now() - timedelta(minutes=30), periods=30, freq='1min')
    live_sales = np.random.randint(500, 5000, 30)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=live_times.astype(str),
        y=live_sales,
        mode='lines+markers',
        name='Live Sales',
        line=dict(color='#1E88E5', width=2),
        marker=dict(size=8, color='#FF6B6B')
    ))
    
    fig.add_hline(y=np.mean(live_sales), line_dash="dash", line_color="red", 
                  annotation_text=f"Average: ${np.mean(live_sales):.0f}")
    
    fig.update_layout(
        title="Live Sales (Last 30 Minutes)",
        xaxis_title="Time",
        yaxis_title="Sales ($)",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Recent transactions
    st.markdown("### Recent Transactions")
    recent_transactions = sales_df.tail(10)[['Date', 'Product', 'Quantity', 'Revenue', 'Customer_Region']]
    st.dataframe(recent_transactions, use_container_width=True)
    
    # Sales velocity
    st.markdown("### Sales Velocity")
    hourly_sales = sales_df.groupby(sales_df['Date'].dt.hour)['Revenue'].sum().reset_index()
    hourly_sales.columns = ['Hour', 'Revenue']
    
    fig = px.bar(hourly_sales, x='Hour', y='Revenue', title='Sales by Hour of Day',
                 color='Revenue', color_continuous_scale='Viridis')
    st.plotly_chart(fig, use_container_width=True)

# ==================== NEW FEATURE 3: PREDICTIVE ANALYTICS ====================
def predictive_analytics_dashboard():
    """Predictive analytics and forecasting"""
    st.markdown('<div class="sub-header">🔮 Predictive Analytics</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📈 Sales Forecasting", "🎯 Demand Prediction", "📊 Trend Analysis"])
    
    with tab1:
        st.markdown("### Sales Forecasting")
        
        forecast_days = st.slider("Forecast Days", 7, 90, 30, key="forecast_days")
        forecast_model = st.selectbox("Forecast Model", ["Exponential Smoothing", "ARIMA", "Moving Average"], key="forecast_model")
        
        if st.button("Generate Forecast", key="generate_forecast"):
            with st.spinner("Generating forecast..."):
                daily_sales = sales_df.groupby('Date')['Revenue'].sum()
                daily_sales.index = pd.DatetimeIndex(daily_sales.index)
                
                if forecast_model == "Exponential Smoothing":
                    model = ExponentialSmoothing(daily_sales, seasonal_periods=7, trend='add', seasonal='add')
                    fitted = model.fit()
                    forecast = fitted.forecast(forecast_days)
                elif forecast_model == "ARIMA":
                    model = ARIMA(daily_sales, order=(1, 1, 1))
                    fitted = model.fit()
                    forecast = fitted.forecast(steps=forecast_days)
                else:  # Moving Average
                    window = 7
                    ma = daily_sales.rolling(window=window).mean()
                    forecast = pd.Series([ma.iloc[-1]] * forecast_days)
                    forecast.index = pd.date_range(start=daily_sales.index[-1] + timedelta(days=1), periods=forecast_days, freq='D')
                
                # Plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=daily_sales.index[-90:].astype(str),
                    y=daily_sales.values[-90:],
                    mode='lines',
                    name='Historical',
                    line=dict(color='#1E88E5', width=2)
                ))
                
                fig.add_trace(go.Scatter(
                    x=forecast.index.astype(str),
                    y=forecast.values,
                    mode='lines+markers',
                    name='Forecast',
                    line=dict(color='#FF6B6B', width=2, dash='dash'),
                    marker=dict(size=6)
                ))
                
                fig.update_layout(
                    title=f"Sales Forecast - Next {forecast_days} Days",
                    xaxis_title="Date",
                    yaxis_title="Revenue ($)",
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Forecast summary
                total_forecast = forecast.sum()
                avg_daily = forecast.mean()
                peak_day = forecast.max()
                peak_date = forecast.idxmax()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Forecast", f"${total_forecast:,.0f}")
                with col2:
                    st.metric("Avg Daily", f"${avg_daily:,.0f}")
                with col3:
                    st.metric(f"Peak Day ({peak_date.strftime('%Y-%m-%d')})", f"${peak_day:,.0f}")
    
    with tab2:
        st.markdown("### Demand Prediction by Product")
        
        top_products = sales_df.groupby('Product')['Quantity'].sum().nlargest(10).index.tolist()
        selected_product = st.selectbox("Select Product", top_products, key="demand_product")
        
        if st.button("Predict Demand", key="predict_demand"):
            product_data = sales_df[sales_df['Product'] == selected_product]
            daily_demand = product_data.groupby('Date')['Quantity'].sum()
            
            # Simple prediction using moving average
            ma = daily_demand.rolling(window=7).mean()
            next_7_days = ma.iloc[-1] if not ma.empty else 0
            
            st.metric(f"Predicted Demand for {selected_product} (Next 7 Days)", f"{next_7_days:.0f} units")
            
            fig = px.line(daily_demand.tail(30), title=f"Daily Demand - {selected_product}")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("### Trend Analysis")
        
        trend_metric = st.selectbox("Select Metric", ["Revenue", "Quantity"], key="trend_metric")
        
        # Decompose time series
        daily_data = sales_df.groupby('Date')[trend_metric].sum()
        daily_data.index = pd.DatetimeIndex(daily_data.index)
        
        try:
            decomposition = seasonal_decompose(daily_data, model='additive', period=30)
            
            fig = make_subplots(rows=4, cols=1, subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'))
            
            fig.add_trace(go.Scatter(x=decomposition.observed.index.astype(str), y=decomposition.observed.values, mode='lines'), row=1, col=1)
            fig.add_trace(go.Scatter(x=decomposition.trend.index.astype(str), y=decomposition.trend.values, mode='lines', line=dict(color='red')), row=2, col=1)
            fig.add_trace(go.Scatter(x=decomposition.seasonal.index.astype(str), y=decomposition.seasonal.values, mode='lines', line=dict(color='green')), row=3, col=1)
            fig.add_trace(go.Scatter(x=decomposition.resid.index.astype(str), y=decomposition.resid.values, mode='lines', line=dict(color='orange')), row=4, col=1)
            
            fig.update_layout(height=800, title="Time Series Decomposition")
            st.plotly_chart(fig, use_container_width=True)
        except:
            st.warning("Insufficient data for decomposition. Need more data points.")

# ==================== NEW FEATURE 4: CUSTOMER JOURNEY ANALYTICS ====================
def customer_journey_dashboard():
    """Customer journey and behavior analytics"""
    st.markdown('<div class="sub-header">👣 Customer Journey Analytics</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["🔄 Conversion Funnel", "📊 Cohort Analysis", "🎯 Behavior Patterns"])
    
    with tab1:
        st.markdown("### Customer Conversion Funnel")
        
        # Simulate funnel data
        funnel_stages = ['Visitors', 'Added to Cart', 'Started Checkout', 'Completed Purchase']
        funnel_values = [10000, 3200, 1800, 950]
        
        fig = go.Figure(go.Funnel(
            y=funnel_stages,
            x=funnel_values,
            textposition="inside",
            textinfo="value+percent initial",
            marker=dict(color=["#1E88E5", "#FF6B6B", "#4CAF50", "#FFC107"])
        ))
        
        fig.update_layout(title="Conversion Funnel", height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        conversion_rate = (funnel_values[-1] / funnel_values[0]) * 100
        st.metric("Overall Conversion Rate", f"{conversion_rate:.1f}%")
    
    with tab2:
        st.markdown("### Cohort Analysis")
        
        # Create cohort data safely - FIXED VERSION
        if 'Customer_ID' in sales_df.columns:
            # Make a copy to avoid modifying original
            cohort_df = sales_df.copy()
            cohort_df['Date'] = pd.to_datetime(cohort_df['Date'])
            cohort_df['Cohort'] = cohort_df['Date'].dt.to_period('M').astype(str)
            cohort_df['Month_Num'] = cohort_df['Date'].dt.month
            
            cohort_data = cohort_df.groupby(['Cohort', 'Month_Num'])['Customer_ID'].nunique().reset_index()
            
            if not cohort_data.empty and len(cohort_data['Cohort'].unique()) > 1:
                pivot_data = cohort_data.pivot(index='Cohort', columns='Month_Num', values='Customer_ID')
                
                # Clean data for heatmap - replace NaN with 0 and convert to float
                pivot_data = pivot_data.fillna(0).astype(float)
                
                # Use matplotlib imshow instead of plotly for this specific chart
                fig, ax = plt.subplots(figsize=(10, 6))
                im = ax.imshow(pivot_data.values, cmap='YlOrRd', aspect='auto')
                ax.set_xticks(range(len(pivot_data.columns)))
                ax.set_xticklabels(pivot_data.columns)
                ax.set_yticks(range(len(pivot_data.index)))
                ax.set_yticklabels(pivot_data.index)
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
                plt.colorbar(im, ax=ax, label='Customer Count')
                ax.set_title("Cohort Retention Matrix")
                st.pyplot(fig)
                plt.close()
            else:
                st.info("Insufficient data for cohort analysis (need more cohorts)")
        else:
            st.info("Customer_ID data not available for cohort analysis")
    
    with tab3:
        st.markdown("### Customer Behavior Patterns")
        
        # Purchase frequency distribution
        customer_freq = customers_df['Purchase_Frequency'].value_counts().reset_index()
        customer_freq.columns = ['Frequency', 'Count']
        
        fig = px.bar(customer_freq.head(20), x='Frequency', y='Count', title="Purchase Frequency Distribution")
        st.plotly_chart(fig, use_container_width=True)
        
        # Spending patterns by category
        category_spending = sales_df.groupby('Category')['Revenue'].mean().reset_index()
        fig = px.bar(category_spending, x='Category', y='Revenue', title="Average Spending by Category")
        st.plotly_chart(fig, use_container_width=True)

# ==================== NEW FEATURE 5: PERFORMANCE BENCHMARKING ====================
def performance_benchmark_dashboard():
    """Performance benchmarking and KPIs"""
    st.markdown('<div class="sub-header">📊 Performance Benchmarking</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Key Performance Indicators")
        
        # Calculate KPIs
        total_revenue = sales_df['Revenue'].sum()
        avg_daily = sales_df.groupby('Date')['Revenue'].sum().mean()
        revenue_growth = ((sales_df[sales_df['Date'].dt.month == 12]['Revenue'].sum() - 
                          sales_df[sales_df['Date'].dt.month == 1]['Revenue'].sum()) / 
                         sales_df[sales_df['Date'].dt.month == 1]['Revenue'].sum()) * 100 if sales_df[sales_df['Date'].dt.month == 1]['Revenue'].sum() > 0 else 0
        
        kpi_data = {
            'Metric': ['Total Revenue', 'Avg Daily Revenue', 'Revenue Growth', 'Customer LTV', 'Churn Rate'],
            'Value': [f"${total_revenue:,.0f}", f"${avg_daily:,.0f}", f"{revenue_growth:.1f}%", 
                     f"${customers_df['CLV'].mean():,.0f}", f"{customers_df['Churn_Risk'].mean()*100:.1f}%"],
            'Target': ['$15M', '$45,000', '15%', '$8,000', '5%'],
            'Status': ['✅', '✅' if avg_daily > 40000 else '⚠️', 
                      '✅' if revenue_growth > 10 else '⚠️',
                      '✅' if customers_df['CLV'].mean() > 7000 else '⚠️',
                      '⚠️' if customers_df['Churn_Risk'].mean() > 0.1 else '✅']
        }
        
        kpi_df = pd.DataFrame(kpi_data)
        st.dataframe(kpi_df, use_container_width=True)
    
    with col2:
        st.markdown("### Industry Benchmark Comparison")
        
        benchmarks = {
            'Metric': ['Revenue Growth', 'Customer LTV', 'Conversion Rate', 'Avg Order Value', 'Retention Rate'],
            'Your Performance': [revenue_growth, customers_df['CLV'].mean(), 9.5, sales_df['Revenue'].mean(), 65],
            'Industry Average': [12, 6500, 8.5, 95, 60],
            'Top Performer': [25, 12000, 15, 150, 85]
        }
        
        bench_df = pd.DataFrame(benchmarks)
        st.dataframe(bench_df, use_container_width=True)
        
        # Radar chart for comparison
        categories = benchmarks['Metric']
        your_values = [v if isinstance(v, (int, float)) else 0 for v in benchmarks['Your Performance']]
        industry_values = benchmarks['Industry Average']
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=your_values, theta=categories, fill='toself', name='Your Performance'))
        fig.add_trace(go.Scatterpolar(r=industry_values, theta=categories, fill='toself', name='Industry Average'))
        
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, max(your_values + industry_values)])), 
                         showlegend=True, title="Performance Radar Chart")
        st.plotly_chart(fig, use_container_width=True)

# ==================== NEW FEATURE 6: EXPORT & SHARE ====================
def export_share_dashboard():
    """Export and sharing features"""
    st.markdown('<div class="sub-header">📤 Export & Share</div>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📥 Export Data", "🔗 Share Dashboard"])
    
    with tab1:
        export_type = st.selectbox("Export Type", ["Sales Data", "Customer Data", "Analytics Report"], key="export_type")
        export_format = st.selectbox("Format", ["CSV", "Excel", "JSON"], key="export_format")
        
        if st.button("Export Data", key="export_btn"):
            if export_type == "Sales Data":
                data = sales_df
            elif export_type == "Customer Data":
                data = customers_df
            else:
                # Create summary report
                data = pd.DataFrame({
                    'Metric': ['Total Revenue', 'Total Customers', 'Avg Order Value', 'Avg CLV'],
                    'Value': [sales_df['Revenue'].sum(), len(customers_df), 
                             sales_df['Revenue'].mean(), customers_df['CLV'].mean()]
                })
            
            csv = data.to_csv(index=False)
            st.download_button("Download", csv, f"{export_type.lower().replace(' ', '_')}.{export_format.lower()}", key="download_btn")
    
    with tab2:
        st.markdown("### Share Dashboard Link")
        dashboard_url = st.text_input("Dashboard URL", "http://localhost:8501", key="dashboard_url")
        share_with = st.multiselect("Share with", ["Team", "Managers", "Executives", "Clients"], key="share_with")
        
        if st.button("Generate Share Link", key="share_btn"):
            st.success(f"Dashboard link generated! Share with: {', '.join(share_with)}")
            st.code(f"{dashboard_url}?share_token={np.random.randint(100000, 999999)}", language="text")

# Role-based dashboards
def executive_dashboard():
    st.markdown('<div class="sub-header">📊 Executive Dashboard</div>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_revenue = sales_df['Revenue'].sum()
    avg_daily_revenue = sales_df.groupby('Date')['Revenue'].sum().mean()
    total_transactions = len(sales_df)
    unique_customers = len(customers_df)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${total_revenue/1e6:.1f}M</div>
            <div class="metric-label">Total Revenue (YTD)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${avg_daily_revenue:,.0f}</div>
            <div class="metric-label">Avg Daily Revenue</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_transactions:,}</div>
            <div class="metric-label">Total Transactions</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{unique_customers:,}</div>
            <div class="metric-label">Active Customers</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Revenue trend
    st.markdown("### 📈 Revenue Trend")
    daily_revenue = sales_df.groupby('Date')['Revenue'].sum().reset_index()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily_revenue['Date'].astype(str),
        y=daily_revenue['Revenue'],
        mode='lines',
        name='Daily Revenue',
        line=dict(color='#1E88E5', width=2),
        fill='tozeroy',
        fillcolor='rgba(30, 136, 229, 0.1)'
    ))
    
    # Add trend line
    z = np.polyfit(range(len(daily_revenue)), daily_revenue['Revenue'], 1)
    trend_line = np.polyval(z, range(len(daily_revenue)))
    fig.add_trace(go.Scatter(
        x=daily_revenue['Date'].astype(str),
        y=trend_line,
        mode='lines',
        name='Trend',
        line=dict(color='#FF6B6B', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title="Daily Revenue with Trend Line",
        xaxis_title="Date",
        yaxis_title="Revenue ($)",
        height=400,
        hovermode='x unified'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Category performance
    col1, col2 = st.columns(2)
    
    with col1:
        category_revenue = sales_df.groupby('Category')['Revenue'].sum().sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            x=category_revenue.values,
            y=category_revenue.index,
            orientation='h',
            marker_color='#1E88E5',
            text=[f'${v/1e3:.0f}K' for v in category_revenue.values],
            textposition='outside'
        ))
        fig.update_layout(
            title="Revenue by Category",
            xaxis_title="Revenue ($)",
            yaxis_title="Category",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        channel_revenue = sales_df.groupby('Marketing_Channel')['Revenue'].sum()
        fig = go.Figure(go.Pie(
            labels=channel_revenue.index,
            values=channel_revenue.values,
            hole=0.3,
            marker_colors=px.colors.qualitative.Set2
        ))
        fig.update_layout(
            title="Revenue by Marketing Channel",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Automated Insights
    st.markdown("### 💡 Automated Insights")
    insights = AutomatedInsights.get_sales_insights(sales_df)
    
    for insight, type_ in insights:
        if type_ == "positive":
            st.markdown(f'<div class="success-box">✅ {insight}</div>', unsafe_allow_html=True)
        elif type_ == "warning":
            st.markdown(f'<div class="warning-box">⚠️ {insight}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="insight-box">💡 {insight}</div>', unsafe_allow_html=True)

def data_scientist_dashboard():
    st.markdown('<div class="sub-header">🔬 Data Scientist Workspace</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Model Training", "Feature Engineering", "Model Comparison"])
    
    with tab1:
        st.markdown("### 🤖 Model Training & Tuning")
        
        # Prepare features
        features = ['Quantity', 'Unit_Price', 'Discount_Applied', 'Customer_Age']
        X = sales_df[features]
        y = sales_df['Revenue']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Model selection
        model_type = st.selectbox(
            "Select Model",
            ["Random Forest", "Gradient Boosting", "Linear Regression"],
            key="model_type"
        )
        
        # Hyperparameters based on model
        if model_type == "Random Forest":
            n_estimators = st.slider("Number of Trees", 50, 300, 100, key="n_estimators")
            max_depth = st.slider("Max Depth", 3, 20, 10, key="max_depth")
            model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)
        elif model_type == "Gradient Boosting":
            n_estimators = st.slider("Number of Estimators", 50, 300, 100, key="gb_estimators")
            learning_rate = st.slider("Learning Rate", 0.01, 0.3, 0.1, key="learning_rate")
            model = GradientBoostingRegressor(n_estimators=n_estimators, learning_rate=learning_rate, random_state=42)
        else:
            model = LinearRegression()
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        if st.button("🚀 Train Model", key="train_model"):
            with st.spinner("Training model..."):
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                
                # Metrics
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("R² Score", f"{r2:.3f}")
                with col2:
                    st.metric("RMSE", f"${rmse:.2f}")
                with col3:
                    st.metric("MAE", f"${mae:.2f}")
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
                st.info(f"Cross-validation R² scores: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
                
                # Feature importance
                if hasattr(model, 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'Feature': features,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=True)
                    
                    fig = go.Figure(go.Bar(
                        x=importance_df['Importance'],
                        y=importance_df['Feature'],
                        orientation='h',
                        marker_color='#1E88E5'
                    ))
                    fig.update_layout(title="Feature Importance", height=300)
                    st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### 🛠️ Feature Engineering")
        
        st.markdown("#### Create New Features")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Add Revenue per Customer", key="add_revenue_per_customer"):
                sales_df['Revenue_per_Customer'] = sales_df.groupby('Customer_Age')['Revenue'].transform('mean')
                st.success("✅ Added 'Revenue_per_Customer' feature")
        
        with col2:
            if st.button("Add Day of Week", key="add_day_of_week"):
                sales_df['Day_of_Week'] = pd.to_datetime(sales_df['Date']).dt.dayofweek
                st.success("✅ Added 'Day_of_Week' feature")
        
        st.markdown("#### Correlation Analysis")
        numeric_cols = sales_df.select_dtypes(include=[np.number]).columns
        corr_matrix = sales_df[numeric_cols].corr()
        
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", color_continuous_scale='RdBu')
        fig.update_layout(title="Feature Correlation Matrix", height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("### 📊 Model Comparison")
        
        if st.button("Run Model Comparison", key="model_comparison"):
            with st.spinner("Comparing models..."):
                models = {
                    'Linear Regression': LinearRegression(),
                    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
                    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
                }
                
                results = []
                X = sales_df[features]
                y = sales_df['Revenue']
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                for name, model in models.items():
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    r2 = r2_score(y_test, y_pred)
                    results.append({'Model': name, 'R² Score': r2})
                
                results_df = pd.DataFrame(results).sort_values('R² Score', ascending=False)
                
                fig = go.Figure(go.Bar(
                    x=results_df['Model'],
                    y=results_df['R² Score'],
                    marker_color=['#4CAF50' if i == 0 else '#1E88E5' for i in range(len(results_df))]
                ))
                fig.update_layout(title="Model Performance Comparison", yaxis_title="R² Score", height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                best_model = results_df.iloc[0]['Model']
                st.success(f"🏆 Best performing model: {best_model}")

def sales_manager_dashboard():
    st.markdown('<div class="sub-header">📈 Sales Manager Dashboard</div>', unsafe_allow_html=True)
    
    # Sales KPIs
    col1, col2, col3 = st.columns(3)
    
    # Current month vs last month
    current_month = sales_df[sales_df['Date'].dt.month == datetime.now().month]['Revenue'].sum()
    last_month = sales_df[sales_df['Date'].dt.month == datetime.now().month - 1]['Revenue'].sum() if datetime.now().month > 1 else 0
    mom_change = ((current_month - last_month) / last_month * 100) if last_month > 0 else 0
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${current_month:,.0f}</div>
            <div class="metric-label">Current Month Revenue</div>
            <div class="{'trend-up' if mom_change > 0 else 'trend-down'}">
                {mom_change:+.1f}% vs last month
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Average order value
    avg_order = sales_df['Revenue'].mean()
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${avg_order:,.0f}</div>
            <div class="metric-label">Average Order Value</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Customer lifetime value
    avg_clv = customers_df['CLV'].mean()
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${avg_clv:,.0f}</div>
            <div class="metric-label">Average Customer Lifetime Value</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Sales forecast
    st.markdown("### 🔮 Sales Forecast")
    
    forecast_periods = st.slider("Forecast Period (Days)", 7, 90, 30, key="forecast_periods")
    
    if st.button("Generate Forecast", key="sales_forecast"):
        with st.spinner("Generating forecast..."):
            daily_sales = sales_df.groupby('Date')['Revenue'].sum()
            daily_sales.index = pd.DatetimeIndex(daily_sales.index)
            
            # Simple exponential smoothing
            model = ExponentialSmoothing(daily_sales, seasonal_periods=7, trend='add', seasonal='add')
            fitted = model.fit()
            forecast = fitted.forecast(forecast_periods)
            
            # Plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=daily_sales.index[-90:].astype(str),
                y=daily_sales.values[-90:],
                mode='lines',
                name='Historical',
                line=dict(color='#1E88E5', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=forecast.index.astype(str),
                y=forecast.values,
                mode='lines+markers',
                name='Forecast',
                line=dict(color='#FF6B6B', width=2, dash='dash'),
                marker=dict(size=6)
            ))
            
            fig.update_layout(
                title=f"Sales Forecast - Next {forecast_periods} Days",
                xaxis_title="Date",
                yaxis_title="Revenue ($)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Display forecast table
            forecast_df = pd.DataFrame({
                'Date': forecast.index.astype(str),
                'Forecasted Revenue': forecast.values
            })
            st.dataframe(forecast_df, use_container_width=True)
    
    # Top products
    st.markdown("### 🏆 Top Performing Products")
    top_products = sales_df.groupby('Product')['Revenue'].sum().sort_values(ascending=False).head(10)
    
    fig = go.Figure(go.Bar(
        x=top_products.values,
        y=top_products.index,
        orientation='h',
        marker_color='#1E88E5',
        text=[f'${v:,.0f}' for v in top_products.values],
        textposition='outside'
    ))
    fig.update_layout(
        title="Top 10 Products by Revenue",
        xaxis_title="Revenue ($)",
        yaxis_title="Product",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

def marketing_dashboard():
    st.markdown('<div class="sub-header">🎯 Marketing Dashboard</div>', unsafe_allow_html=True)
    
    # Customer segmentation
    st.markdown("### 👥 Customer Segmentation")
    
    n_clusters = st.slider("Number of Customer Segments", 2, 8, 4, key="n_clusters")
    
    if st.button("Run Segmentation", key="run_segmentation"):
        with st.spinner("Segmenting customers..."):
            # Prepare features
            features = ['Annual_Income', 'Spending_Score', 'Purchase_Frequency', 'Avg_Order_Value']
            X = customers_df[features]
            
            # Scale and cluster
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            customers_df['Segment'] = kmeans.fit_predict(X_scaled)
            
            # Silhouette score
            sil_score = silhouette_score(X_scaled, customers_df['Segment'])
            st.success(f"✅ Segmentation complete! Silhouette Score: {sil_score:.3f}")
            
            # Visualization
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            viz_df = pd.DataFrame({
                'PC1': X_pca[:, 0],
                'PC2': X_pca[:, 1],
                'Segment': customers_df['Segment'].astype(str),
                'Annual_Income': customers_df['Annual_Income'],
                'Spending_Score': customers_df['Spending_Score']
            })
            
            fig = px.scatter(
                viz_df,
                x='PC1',
                y='PC2',
                color='Segment',
                title=f'Customer Segments (PCA Visualization)',
                color_discrete_sequence=px.colors.qualitative.Set1,
                hover_data=['Annual_Income', 'Spending_Score']
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Segment profiles
            segment_profiles = customers_df.groupby('Segment').agg({
                'Customer_ID': 'count',
                'Annual_Income': 'mean',
                'Spending_Score': 'mean',
                'Purchase_Frequency': 'mean',
                'Avg_Order_Value': 'mean',
                'Loyalty_Score': 'mean'
            }).round(2)
            
            segment_profiles.columns = ['Count', 'Avg Income', 'Spending Score', 'Frequency', 'Order Value', 'Loyalty']
            st.dataframe(segment_profiles, use_container_width=True)
            
            # Marketing recommendations per segment
            st.markdown("### 💡 Marketing Campaign Suggestions")
            
            for segment in sorted(customers_df['Segment'].unique()):
                seg_data = customers_df[customers_df['Segment'] == segment]
                avg_income = seg_data['Annual_Income'].mean()
                avg_score = seg_data['Spending_Score'].mean()
                
                with st.expander(f"📢 Segment {segment} - {len(seg_data)} customers"):
                    if avg_income > 80 and avg_score > 70:
                        st.markdown("""
                        **🎯 Premium Segment Strategy:**
                        - Exclusive VIP offers and early access
                        - Personalized luxury product recommendations
                        - High-end loyalty program with premium rewards
                        - Suggested channel: Email + Direct Mail
                        """)
                    elif avg_income < 50:
                        st.markdown("""
                        **💰 Value Segment Strategy:**
                        - Discount campaigns and bundle deals
                        - Flash sales and limited-time offers
                        - Budget-friendly product recommendations
                        - Suggested channel: Social Media + Email
                        """)
                    else:
                        st.markdown("""
                        **📈 Growth Segment Strategy:**
                        - Engagement and reactivation campaigns
                        - Cross-selling and upselling opportunities
                        - Referral programs to acquire similar customers
                        - Suggested channel: Social Media + Search
                        """)
    
    # Customer insights
    st.markdown("### 📊 Customer Insights")
    customer_insights = AutomatedInsights.get_customer_insights(customers_df)
    
    for insight, type_ in customer_insights:
        if type_ == "positive":
            st.markdown(f'<div class="success-box">✅ {insight}</div>', unsafe_allow_html=True)
        elif type_ == "warning":
            st.markdown(f'<div class="warning-box">⚠️ {insight}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="insight-box">💡 {insight}</div>', unsafe_allow_html=True)

# Main app
def main():
    st.markdown('<div class="main-header">🎯 Enterprise Sales Intelligence Platform</div>', unsafe_allow_html=True)
    
    # Role selector - Updated with new features
    st.markdown('<div class="role-selector">', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col2:
        role = st.selectbox(
            "Select Your Role",
            ["Business Executive", "Data Scientist", "Sales Manager", "Marketing Team",
             "🔍 Anomaly & Distribution", "📡 Real-Time Monitor", "🔮 Predictive Analytics",
             "👣 Customer Journey", "📊 Performance Benchmarks", "📤 Export & Share"],
            key="role_selector"
        )
        st.session_state.user_role = role
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Display appropriate dashboard based on role
    if st.session_state.user_role == "Business Executive":
        executive_dashboard()
    elif st.session_state.user_role == "Data Scientist":
        data_scientist_dashboard()
    elif st.session_state.user_role == "Sales Manager":
        sales_manager_dashboard()
    elif st.session_state.user_role == "Marketing Team":
        marketing_dashboard()
    elif st.session_state.user_role == "🔍 Anomaly & Distribution":
        anomaly_distribution_dashboard()
    elif st.session_state.user_role == "📡 Real-Time Monitor":
        realtime_monitor_dashboard()
    elif st.session_state.user_role == "🔮 Predictive Analytics":
        predictive_analytics_dashboard()
    elif st.session_state.user_role == "👣 Customer Journey":
        customer_journey_dashboard()
    elif st.session_state.user_role == "📊 Performance Benchmarks":
        performance_benchmark_dashboard()
    elif st.session_state.user_role == "📤 Export & Share":
        export_share_dashboard()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #7F8C8D; padding: 1rem;">
        <p>🏢 Enterprise Sales Intelligence Platform | Powered by AI & Machine Learning</p>
        <p>📊 Real-time analytics | 🎯 Automated insights | 💡 Data-driven decisions</p>
        <p>🔍 Anomaly Detection | 📈 Distribution Analysis | 🔮 Predictive Analytics | 👣 Customer Journey</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
