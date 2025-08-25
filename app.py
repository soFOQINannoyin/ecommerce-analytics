# E-commerce Customer Analytics - Complete Code
# Author: Data Analytics Project
# Description: End-to-end customer analytics pipeline

# =============================================================================
# IMPORTS AND SETUP
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LinearRegression
from scipy.stats import chi2_contingency
from mlxtend.frequent_patterns import apriori, association_rules

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# =============================================================================
# PHASE 1: DATA GENERATION AND CLEANING
# =============================================================================

def generate_sample_data():
    """Generate sample e-commerce data for analysis"""
    np.random.seed(42)
    
    # Generate Customers Data
    n_customers = 5000
    customers = pd.DataFrame({
        'CustomerID': range(1, n_customers + 1),
        'CustomerName': [f'Customer_{i}' for i in range(1, n_customers + 1)],
        'Email': [f'customer_{i}@email.com' for i in range(1, n_customers + 1)],
        'RegistrationDate': pd.date_range('2020-01-01', periods=n_customers, freq='H'),
        'Age': np.random.normal(40, 15, n_customers).astype(int),
        'Gender': np.random.choice(['M', 'F'], n_customers, p=[0.45, 0.55]),
        'City': np.random.choice(['New York', 'London', 'Paris', 'Tokyo', 'Sydney'], n_customers),
        'Country': np.random.choice(['USA', 'UK', 'France', 'Japan', 'Australia'], n_customers)
    })
    
    # Generate Products Data
    n_products = 500
    categories = ['Electronics', 'Clothing', 'Home', 'Books', 'Sports', 'Beauty']
    products = pd.DataFrame({
        'ProductID': range(1, n_products + 1),
        'ProductName': [f'Product_{i}' for i in range(1, n_products + 1)],
        'Category': np.random.choice(categories, n_products),
        'Price': np.random.uniform(10, 500, n_products).round(2),
        'Cost': np.random.uniform(5, 250, n_products).round(2)
    })
    
    # Generate Transactions Data
    n_transactions = 50000
    transactions = []
    
    for _ in range(n_transactions):
        customer_id = np.random.choice(customers['CustomerID'])
        product_id = np.random.choice(products['ProductID'])
        quantity = np.random.choice([1, 2, 3, 4, 5], p=[0.5, 0.25, 0.15, 0.07, 0.03])
        order_date = pd.Timestamp('2020-01-01') + pd.Timedelta(days=np.random.randint(0, 1460))
        
        transactions.append({
            'TransactionID': len(transactions) + 1,
            'CustomerID': customer_id,
            'ProductID': product_id,
            'OrderDate': order_date,
            'Quantity': quantity,
            'Price': products[products['ProductID'] == product_id]['Price'].iloc[0]
        })
    
    transactions_df = pd.DataFrame(transactions)
    transactions_df['TotalAmount'] = transactions_df['Quantity'] * transactions_df['Price']
    
    return customers, products, transactions_df

def clean_data(customers, products, transactions):
    """Clean and prepare data for analysis"""
    print("Starting data cleaning...")
    
    # Remove duplicates
    customers = customers.drop_duplicates(subset=['CustomerID'])
    products = products.drop_duplicates(subset=['ProductID'])
    transactions = transactions.drop_duplicates()
    
    # Handle missing values
    customers['Age'] = customers['Age'].fillna(customers['Age'].median())
    transactions = transactions.dropna()
    
    # Data type corrections
    transactions['OrderDate'] = pd.to_datetime(transactions['OrderDate'])
    customers['RegistrationDate'] = pd.to_datetime(customers['RegistrationDate'])
    
    # Remove outliers (keep transactions within reasonable bounds)
    transactions = transactions[transactions['TotalAmount'] <= transactions['TotalAmount'].quantile(0.99)]
    
    print(f"Cleaned data - Customers: {len(customers)}, Products: {len(products)}, Transactions: {len(transactions)}")
    return customers, products, transactions

# =============================================================================
# PHASE 2: EXPLORATORY DATA ANALYSIS
# =============================================================================

def perform_eda(customers, products, transactions):
    """Comprehensive exploratory data analysis"""
    print("Performing Exploratory Data Analysis...")
    
    # Basic statistics
    print("\n=== BASIC STATISTICS ===")
    print(f"Total Customers: {customers['CustomerID'].nunique()}")
    print(f"Total Products: {products['ProductID'].nunique()}")
    print(f"Total Transactions: {len(transactions)}")
    print(f"Total Revenue: ${transactions['TotalAmount'].sum():,.2f}")
    print(f"Average Order Value: ${transactions['TotalAmount'].mean():.2f}")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('E-commerce Data Analysis Dashboard', fontsize=16)
    
    # 1. Monthly sales trend
    monthly_sales = transactions.groupby(transactions['OrderDate'].dt.to_period('M'))['TotalAmount'].sum()
    axes[0,0].plot(monthly_sales.index.astype(str), monthly_sales.values, marker='o')
    axes[0,0].set_title('Monthly Sales Trend')
    axes[0,0].set_xlabel('Month')
    axes[0,0].set_ylabel('Sales ($)')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # 2. Category performance
    category_sales = transactions.merge(products, on='ProductID').groupby('Category')['TotalAmount'].sum().sort_values(ascending=False)
    axes[0,1].bar(category_sales.index, category_sales.values, color='skyblue')
    axes[0,1].set_title('Sales by Category')
    axes[0,1].set_xlabel('Category')
    axes[0,1].set_ylabel('Sales ($)')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    # 3. Customer age distribution
    axes[0,2].hist(customers['Age'], bins=30, color='lightgreen', alpha=0.7)
    axes[0,2].set_title('Customer Age Distribution')
    axes[0,2].set_xlabel('Age')
    axes[0,2].set_ylabel('Frequency')
    
    # 4. Order value distribution
    axes[1,0].hist(transactions['TotalAmount'], bins=50, color='coral', alpha=0.7)
    axes[1,0].set_title('Order Value Distribution')
    axes[1,0].set_xlabel('Order Value ($)')
    axes[1,0].set_ylabel('Frequency')
    
    # 5. Gender distribution
    gender_counts = customers['Gender'].value_counts()
    axes[1,1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', colors=['lightblue', 'pink'])
    axes[1,1].set_title('Customer Gender Distribution')
    
    # 6. Top countries
    country_counts = customers['Country'].value_counts().head(5)
    axes[1,2].bar(country_counts.index, country_counts.values, color='gold')
    axes[1,2].set_title('Top 5 Countries by Customer Count')
    axes[1,2].set_xlabel('Country')
    axes[1,2].set_ylabel('Number of Customers')
    
    plt.tight_layout()
    plt.show()
    
    return monthly_sales, category_sales

# =============================================================================
# PHASE 3: CUSTOMER SEGMENTATION (RFM ANALYSIS)
# =============================================================================

def calculate_rfm(transactions):
    """Calculate RFM (Recency, Frequency, Monetary) scores for customer segmentation"""
    print("Calculating RFM Analysis...")
    
    # Set analysis date as the last transaction date plus 1 day
    analysis_date = transactions['OrderDate'].max() + timedelta(days=1)
    
    # Calculate RFM metrics
    rfm = transactions.groupby('CustomerID').agg({
        'OrderDate': lambda x: (analysis_date - x.max()).days,  # Recency
        'TransactionID': 'count',  # Frequency
        'TotalAmount': 'sum'  # Monetary
    }).reset_index()
    
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    
    # Create RFM scores (1-5 scale)
    rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1])
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1,2,3,4,5])
    
    # Combine scores
    rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
    
    # Customer segmentation
    def segment_customers(row):
        if row['RFM_Score'] in ['555', '554', '544', '545', '454', '455', '445']:
            return 'Champions'
        elif row['RFM_Score'] in ['543', '444', '435', '355', '354', '345', '344', '335']:
            return 'Loyal Customers'
        elif row['RFM_Score'] in ['512', '511', '422', '421', '412', '411', '311']:
            return 'Potential Loyalists'
        elif row['RFM_Score'] in ['155', '154', '144', '214', '215', '115', '114']:
            return 'Big Spenders'
        elif row['RFM_Score'] in ['331', '321', '231', '241', '251']:
            return 'At Risk'
        elif row['RFM_Score'] in ['155', '154', '144', '214', '215']:
            return 'Cannot Lose Them'
        elif row['RFM_Score'] in ['111', '112', '121', '131', '141']:
            return 'Lost'
        else:
            return 'Others'
    
    rfm['Segment'] = rfm.apply(segment_customers, axis=1)
    
    # Visualize segments
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    segment_counts = rfm['Segment'].value_counts()
    plt.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%')
    plt.title('Customer Segments Distribution')
    
    plt.subplot(2, 2, 2)
    segment_revenue = rfm.groupby('Segment')['Monetary'].sum().sort_values(ascending=False)
    plt.bar(segment_revenue.index, segment_revenue.values, color='lightblue')
    plt.title('Revenue by Segment')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 2, 3)
    plt.scatter(rfm['Frequency'], rfm['Monetary'], c=rfm['Recency'], cmap='viridis', alpha=0.6)
    plt.xlabel('Frequency')
    plt.ylabel('Monetary')
    plt.title('RFM Analysis Scatter Plot')
    plt.colorbar(label='Recency')
    
    plt.subplot(2, 2, 4)
    rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().plot(kind='bar')
    plt.title('Average RFM Values by Segment')
    plt.xticks(rotation=45)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    return rfm

def perform_kmeans_clustering(rfm):
    """Perform K-means clustering on RFM data"""
    print("Performing K-means clustering...")
    
    # Prepare data for clustering
    rfm_scaled = rfm[['Recency', 'Frequency', 'Monetary']].copy()
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_scaled)
    
    # Determine optimal number of clusters using elbow method
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, random_state=42)
        kmeans.fit(rfm_scaled)
        wcss.append(kmeans.inertia_)
    
    # Plot elbow curve
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, 11), wcss, marker='o')
    plt.title('Elbow Method for Optimal Clusters')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    
    # Apply K-means with optimal clusters (let's use 4)
    optimal_clusters = 4
    kmeans = KMeans(n_clusters=optimal_clusters, random_state=42)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # Visualize clusters
    plt.subplot(1, 2, 2)
    colors = ['red', 'blue', 'green', 'orange']
    for i in range(optimal_clusters):
        cluster_data = rfm[rfm['Cluster'] == i]
        plt.scatter(cluster_data['Frequency'], cluster_data['Monetary'], 
                   c=colors[i], label=f'Cluster {i}', alpha=0.6)
    plt.xlabel('Frequency')
    plt.ylabel('Monetary')
    plt.title('K-means Clustering Results')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    return rfm

# =============================================================================
# PHASE 4: ADVANCED ANALYTICS
# =============================================================================

def calculate_clv(transactions, customers):
    """Calculate Customer Lifetime Value"""
    print("Calculating Customer Lifetime Value...")
    
    # Calculate historical CLV
    customer_metrics = transactions.groupby('CustomerID').agg({
        'TotalAmount': ['sum', 'mean', 'count'],
        'OrderDate': ['min', 'max']
    }).reset_index()
    
    # Flatten column names
    customer_metrics.columns = ['CustomerID', 'TotalRevenue', 'AOV', 'Frequency', 'FirstPurchase', 'LastPurchase']
    
    # Calculate customer lifespan in days
    customer_metrics['Lifespan'] = (customer_metrics['LastPurchase'] - customer_metrics['FirstPurchase']).dt.days
    customer_metrics['Lifespan'] = customer_metrics['Lifespan'].replace(0, 1)  # Handle same-day purchases
    
    # Calculate purchase frequency (purchases per day)
    customer_metrics['PurchaseFrequency'] = customer_metrics['Frequency'] / customer_metrics['Lifespan']
    
    # Simple CLV calculation: AOV * Purchase Frequency * Lifespan
    customer_metrics['CLV'] = customer_metrics['AOV'] * customer_metrics['PurchaseFrequency'] * customer_metrics['Lifespan']
    
    # Merge with customer data
    clv_data = customer_metrics.merge(customers, on='CustomerID')
    
    # Visualize CLV distribution
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.hist(clv_data['CLV'], bins=50, color='skyblue', alpha=0.7)
    plt.title('CLV Distribution')
    plt.xlabel('Customer Lifetime Value ($)')
    plt.ylabel('Frequency')
    
    plt.subplot(2, 3, 2)
    clv_by_country = clv_data.groupby('Country')['CLV'].mean().sort_values(ascending=False)
    plt.bar(clv_by_country.index, clv_by_country.values, color='lightgreen')
    plt.title('Average CLV by Country')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 3, 3)
    plt.scatter(clv_data['AOV'], clv_data['CLV'], alpha=0.6, color='coral')
    plt.xlabel('Average Order Value ($)')
    plt.ylabel('CLV ($)')
    plt.title('AOV vs CLV Relationship')
    
    plt.subplot(2, 3, 4)
    clv_by_age = clv_data.groupby(pd.cut(clv_data['Age'], bins=5))['CLV'].mean()
    plt.bar(range(len(clv_by_age)), clv_by_age.values, color='gold')
    plt.title('CLV by Age Group')
    plt.xticks(range(len(clv_by_age)), [str(x) for x in clv_by_age.index], rotation=45)
    
    plt.subplot(2, 3, 5)
    clv_by_gender = clv_data.groupby('Gender')['CLV'].mean()
    plt.bar(clv_by_gender.index, clv_by_gender.values, color=['lightblue', 'pink'])
    plt.title('Average CLV by Gender')
    
    plt.subplot(2, 3, 6)
    top_customers = clv_data.nlargest(10, 'CLV')
    plt.barh(range(len(top_customers)), top_customers['CLV'], color='purple')
    plt.title('Top 10 Customers by CLV')
    plt.xlabel('CLV ($)')
    plt.yticks(range(len(top_customers)), [f'Customer {i}' for i in range(1, 11)])
    
    plt.tight_layout()
    plt.show()
    
    return clv_data

def churn_prediction(transactions, customers):
    """Build churn prediction model"""
    print("Building churn prediction model...")
    
    # Define churn (no purchase in last 6 months)
    analysis_date = transactions['OrderDate'].max()
    churn_threshold = analysis_date - timedelta(days=180)
    
    # Calculate features for churn prediction
    customer_features = transactions.groupby('CustomerID').agg({
        'OrderDate': ['max', 'min', 'count'],
        'TotalAmount': ['sum', 'mean', 'std'],
        'Quantity': 'sum'
    }).reset_index()
    
    # Flatten columns
    customer_features.columns = ['CustomerID', 'LastPurchase', 'FirstPurchase', 'Frequency', 
                                'TotalSpent', 'AvgOrderValue', 'SpendingStd', 'TotalQuantity']
    
    # Calculate additional features
    customer_features['DaysSinceLastPurchase'] = (analysis_date - customer_features['LastPurchase']).dt.days
    customer_features['CustomerLifespan'] = (customer_features['LastPurchase'] - customer_features['FirstPurchase']).dt.days
    customer_features['SpendingStd'] = customer_features['SpendingStd'].fillna(0)
    
    # Define churn target
    customer_features['Churned'] = (customer_features['LastPurchase'] < churn_threshold).astype(int)
    
    # Merge with customer demographics
    features_with_demo = customer_features.merge(customers[['CustomerID', 'Age', 'Gender']], on='CustomerID')
    features_with_demo['Gender'] = features_with_demo['Gender'].map({'M': 1, 'F': 0})
    
    # Prepare features for modeling
    feature_columns = ['Frequency', 'TotalSpent', 'AvgOrderValue', 'SpendingStd', 
                      'TotalQuantity', 'DaysSinceLastPurchase', 'CustomerLifespan', 'Age', 'Gender']
    
    X = features_with_demo[feature_columns]
    y = features_with_demo['Churned']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf_model.predict(X_test)
    
    # Model evaluation
    print("\nChurn Prediction Model Results:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    # Visualizations
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.bar(feature_importance['Feature'], feature_importance['Importance'], color='skyblue')
    plt.title('Feature Importance for Churn Prediction')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 3, 2)
    churn_rate = features_with_demo['Churned'].value_counts()
    plt.pie(churn_rate.values, labels=['Active', 'Churned'], autopct='%1.1f%%', colors=['green', 'red'])
    plt.title('Overall Churn Rate')
    
    plt.subplot(2, 3, 3)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    plt.subplot(2, 3, 4)
    churned_customers = features_with_demo[features_with_demo['Churned'] == 1]
    active_customers = features_with_demo[features_with_demo['Churned'] == 0]
    plt.hist(churned_customers['DaysSinceLastPurchase'], bins=30, alpha=0.5, label='Churned', color='red')
    plt.hist(active_customers['DaysSinceLastPurchase'], bins=30, alpha=0.5, label='Active', color='green')
    plt.xlabel('Days Since Last Purchase')
    plt.ylabel('Frequency')
    plt.title('Days Since Last Purchase Distribution')
    plt.legend()
    
    plt.subplot(2, 3, 5)
    plt.boxplot([churned_customers['TotalSpent'], active_customers['TotalSpent']], 
                labels=['Churned', 'Active'])
    plt.title('Total Spending: Churned vs Active')
    plt.ylabel('Total Spent ($)')
    
    plt.subplot(2, 3, 6)
    age_churn = features_with_demo.groupby(pd.cut(features_with_demo['Age'], bins=5))['Churned'].mean()
    plt.bar(range(len(age_churn)), age_churn.values, color='orange')
    plt.title('Churn Rate by Age Group')
    plt.xticks(range(len(age_churn)), [str(x) for x in age_churn.index], rotation=45)
    plt.ylabel('Churn Rate')
    
    plt.tight_layout()
    plt.show()
    
    return rf_model, features_with_demo

def market_basket_analysis(transactions, products):
    """Perform market basket analysis for product recommendations"""
    print("Performing Market Basket Analysis...")
    
    # Create transaction matrix
    basket = transactions.merge(products[['ProductID', 'ProductName']], on='ProductID')
    basket = basket.groupby(['TransactionID', 'ProductName'])['Quantity'].sum().unstack().fillna(0)
    
    # Convert to binary (bought or not bought)
    basket_sets = basket.applymap(lambda x: 1 if x > 0 else 0)
    
    # Apply Apriori algorithm
    frequent_itemsets = apriori(basket_sets, min_support=0.01, use_colnames=True)
    
    # Generate association rules
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
    rules = rules.sort_values('lift', ascending=False).head(20)
    
    # Visualizations
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.scatter(rules['support'], rules['confidence'], s=rules['lift']*10, alpha=0.6, color='blue')
    plt.xlabel('Support')
    plt.ylabel('Confidence')
    plt.title('Association Rules (Bubble size = Lift)')
    
    plt.subplot(2, 2, 2)
    top_rules = rules.head(10)
    plt.barh(range(len(top_rules)), top_rules['lift'], color='coral')
    plt.title('Top 10 Association Rules by Lift')
    plt.xlabel('Lift')
    plt.yticks(range(len(top_rules)), [f"Rule {i}" for i in range(1, len(top_rules)+1)])
    
    plt.subplot(2, 2, 3)
    plt.hist(rules['confidence'], bins=20, color='lightgreen', alpha=0.7)
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.title('Distribution of Rule Confidence')
    
    plt.subplot(2, 2, 4)
    plt.scatter(rules['confidence'], rules['lift'], alpha=0.6, color='purple')
    plt.xlabel('Confidence')
    plt.ylabel('Lift')
    plt.title('Confidence vs Lift')
    
    plt.tight_layout()
    plt.show()
    
    print("\nTop 10 Association Rules:")
    for idx, rule in rules.head(10).iterrows():
        print(f"If customer buys {list(rule['antecedents'])}, they will also buy {list(rule['consequents'])} "
              f"(Confidence: {rule['confidence']:.2f}, Lift: {rule['lift']:.2f})")
    
    return rules

# =============================================================================
# PHASE 5: BUSINESS INSIGHTS AND RECOMMENDATIONS
# =============================================================================

def generate_insights_dashboard(customers, products, transactions, rfm, clv_data):
    """Generate comprehensive business insights dashboard"""
    print("Generating Business Insights Dashboard...")
    
    # Calculate KPIs
    total_revenue = transactions['TotalAmount'].sum()
    total_customers = customers['CustomerID'].nunique()
    avg_clv = clv_data['CLV'].mean()
    top_category = transactions.merge(products, on='ProductID').groupby('Category')['TotalAmount'].sum().idxmax()
    
    # Create dashboard
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=('Monthly Revenue Trend', 'Customer Segments', 
                       'CLV Distribution', 'Category Performance',
                       'Geographic Distribution', 'Key Metrics'),
        specs=[[{'type': 'scatter'}, {'type': 'domain'}],
               [{'type': 'histogram'}, {'type': 'bar'}],
               [{'type': 'bar'}, {'type': 'table'}]]
    )
    
    # Monthly revenue trend
    monthly_revenue = transactions.groupby(transactions['OrderDate'].dt.to_period('M'))['TotalAmount'].sum()
    fig.add_trace(
        go.Scatter(x=[str(x) for x in monthly_revenue.index], y=monthly_revenue.values,
                  mode='lines+markers', name='Revenue'),
        row=1, col=1
    )
    
    # Customer segments
    segment_counts = rfm['Segment'].value_counts()
    fig.add_trace(
        go.Pie(labels=segment_counts.index, values=segment_counts.values),
        row=1, col=2
    )
    
    # CLV distribution
    fig.add_trace(
        go.Histogram(x=clv_data['CLV'], nbinsx=30, name='CLV Distribution'),
        row=2, col=1
    )
    
    # Category performance
    category_revenue = transactions.merge(products, on='ProductID').groupby('Category')['TotalAmount'].sum()
    fig.add_trace(
        go.Bar(x=category_revenue.index, y=category_revenue.values, name='Category Revenue'),
        row=2, col=2
    )
    
    # Geographic distribution
    country_customers = customers['Country'].value_counts()
    fig.add_trace(
        go.Bar(x=country_customers.index, y=country_customers.values, name='Customers by Country'),
        row=3, col=1
    )
    
    # Key metrics table
    metrics_data = [
        ['Total Revenue', f'${total_revenue:,.2f}'],
        ['Total Customers', f'{total_customers:,}'],
        ['Average CLV', f'${avg_clv:.2f}'],
        ['Top Category', top_category],
        ['Avg Order Value', f'${transactions["TotalAmount"].mean():.2f}']
    ]
    
    fig.add_trace(
        go.Table(
            header=dict(values=['Metric', 'Value']),
            cells=dict(values=[[row[0] for row in metrics_data], 
                              [row[1] for row in metrics_data]])
        ),
        row=3, col=2
    )
    
    fig.update_layout(height=1200, title_text="E-commerce Business Intelligence Dashboard")
    fig.show()

def generate_recommendations():
    """Generate actionable business recommendations"""
    recommendations = """
    
    =================================================================
    BUSINESS RECOMMENDATIONS BASED ON ANALYTICS
    =================================================================
    
    1. CUSTOMER RETENTION STRATEGIES:
       - Target 'At Risk' customers with personalized discount campaigns
       - Implement win-back campaigns for 'Lost' customers with 20-30% discounts
       - Create loyalty programs for 'Champions' and 'Loyal Customers'
       - Send re-engagement emails to customers who haven't purchased in 90+ days
    
    2. REVENUE OPTIMIZATION:
       - Focus marketing spend on high-CLV customer segments
       - Implement dynamic pricing for low-margin categories
       - Cross-sell complementary products based on market basket analysis
       - Increase AOV through bundle offers and minimum order incentives
    
    3. PRODUCT STRATEGY:
       - Invest more inventory in top-performing categories
       - Phase out low-performing products with negative margins
       - Launch seasonal campaigns based on monthly sales patterns
       - Create product bundles based on association rules
    
    4. CHURN PREVENTION:
       - Monitor customers with high churn probability scores
       - Implement proactive customer service for at-risk segments
       - Create personalized product recommendations
       - Offer subscription services for frequent purchasers
    
    5. GEOGRAPHIC EXPANSION:
       - Focus expansion efforts on countries with high CLV
       - Tailor marketing messages by geographic preferences
       - Optimize shipping and logistics for key markets
       - Localize product offerings by region
    """
    
    print(recommendations)
    return recommendations

# =============================================================================
# MAIN EXECUTION PIPELINE
# =============================================================================

def main():
    """Main execution pipeline for e-commerce analytics"""
    print("Starting E-commerce Customer Analytics Pipeline...")
    print("="*60)
    
    # Phase 1: Data Generation and Cleaning
    print("\n" + "="*20 + " PHASE 1: DATA SETUP " + "="*20)
    customers, products, transactions = generate_sample_data()
    customers, products, transactions = clean_data(customers, products, transactions)
    
    # Phase 2: Exploratory Data Analysis
    print("\n" + "="*20 + " PHASE 2: EXPLORATORY ANALYSIS " + "="*15)
    monthly_sales, category_sales = perform_eda(customers, products, transactions)
    
    # Phase 3: Customer Segmentation
    print("\n" + "="*20 + " PHASE 3: CUSTOMER SEGMENTATION " + "="*12)
    rfm = calculate_rfm(transactions)
    rfm = perform_kmeans_clustering(rfm)
    
    # Phase 4: Advanced Analytics
    print("\n" + "="*20 + " PHASE 4: ADVANCED ANALYTICS " + "="*15)
    clv_data = calculate_clv(transactions, customers)
    churn_model, churn_features = churn_prediction(transactions, customers)
    association_rules = market_basket_analysis(transactions, products)
    
    # Phase 5: Business Insights
    print("\n" + "="*20 + " PHASE 5: BUSINESS INSIGHTS " + "="*16)
    generate_insights_dashboard(customers, products, transactions, rfm, clv_data)
    recommendations = generate_recommendations()
    
    # Return all results for further analysis
    results = {
        'customers': customers,
        'products': products,
        'transactions': transactions,
        'rfm': rfm,
        'clv_data': clv_data,
        'churn_model': churn_model,
        'churn_features': churn_features,
        'association_rules': association_rules,
        'monthly_sales': monthly_sales,
        'category_sales': category_sales,
        'recommendations': recommendations
    }
    
    print("\n" + "="*60)
    print("Analytics pipeline completed successfully!")
    print("All results stored in 'results' dictionary for further analysis.")
    
    return results

# =============================================================================
# ADDITIONAL UTILITY FUNCTIONS
# =============================================================================

def create_customer_scorecard(customer_id, results):
    """Create individual customer scorecard"""
    customers = results['customers']
    transactions = results['transactions']
    rfm = results['rfm']
    clv_data = results['clv_data']
    
    # Get customer info
    customer_info = customers[customers['CustomerID'] == customer_id].iloc[0]
    customer_transactions = transactions[transactions['CustomerID'] == customer_id]
    customer_rfm = rfm[rfm['CustomerID'] == customer_id].iloc[0]
    customer_clv = clv_data[clv_data['CustomerID'] == customer_id].iloc[0]
    
    print(f"\n{'='*50}")
    print(f"CUSTOMER SCORECARD - ID: {customer_id}")
    print(f"{'='*50}")
    print(f"Name: {customer_info['CustomerName']}")
    print(f"Age: {customer_info['Age']}")
    print(f"Gender: {customer_info['Gender']}")
    print(f"Country: {customer_info['Country']}")
    print(f"Registration Date: {customer_info['RegistrationDate'].strftime('%Y-%m-%d')}")
    print(f"\nTRANSACTION SUMMARY:")
    print(f"Total Orders: {len(customer_transactions)}")
    print(f"Total Spent: ${customer_transactions['TotalAmount'].sum():.2f}")
    print(f"Average Order Value: ${customer_transactions['TotalAmount'].mean():.2f}")
    print(f"First Purchase: {customer_transactions['OrderDate'].min().strftime('%Y-%m-%d')}")
    print(f"Last Purchase: {customer_transactions['OrderDate'].max().strftime('%Y-%m-%d')}")
    print(f"\nRFM ANALYSIS:")
    print(f"Recency Score: {customer_rfm['R_Score']}/5")
    print(f"Frequency Score: {customer_rfm['F_Score']}/5")
    print(f"Monetary Score: {customer_rfm['M_Score']}/5")
    print(f"Customer Segment: {customer_rfm['Segment']}")
    print(f"\nVALUE METRICS:")
    print(f"Customer Lifetime Value: ${customer_clv['CLV']:.2f}")
    print(f"CLV Rank: {(clv_data['CLV'] > customer_clv['CLV']).sum() + 1} out of {len(clv_data)}")

def predict_next_purchase_date(customer_id, results):
    """Predict when a customer is likely to make their next purchase"""
    transactions = results['transactions']
    customer_transactions = transactions[transactions['CustomerID'] == customer_id].sort_values('OrderDate')
    
    if len(customer_transactions) < 2:
        return "Insufficient data for prediction"
    
    # Calculate average days between purchases
    purchase_intervals = customer_transactions['OrderDate'].diff().dt.days.dropna()
    avg_interval = purchase_intervals.mean()
    
    last_purchase = customer_transactions['OrderDate'].max()
    predicted_next_purchase = last_purchase + timedelta(days=int(avg_interval))
    
    return predicted_next_purchase

def calculate_campaign_roi(campaign_cost, targeted_customers, results):
    """Calculate potential ROI for marketing campaigns"""
    clv_data = results['clv_data']
    
    if targeted_customers in ['Champions', 'Loyal Customers', 'At Risk', 'Lost']:
        rfm = results['rfm']
        segment_customers = rfm[rfm['Segment'] == targeted_customers]['CustomerID'].tolist()
        segment_clv = clv_data[clv_data['CustomerID'].isin(segment_customers)]['CLV'].mean()
        num_customers = len(segment_customers)
    else:
        segment_clv = clv_data['CLV'].mean()
        num_customers = len(clv_data)
    
    # Assume 10% response rate and 20% conversion rate
    response_rate = 0.10
    conversion_rate = 0.20
    
    expected_responders = num_customers * response_rate
    expected_converters = expected_responders * conversion_rate
    expected_revenue = expected_converters * segment_clv * 0.3  # 30% of CLV from campaign
    
    roi = ((expected_revenue - campaign_cost) / campaign_cost) * 100
    
    print(f"\nCAMPAIGN ROI ANALYSIS:")
    print(f"Target Segment: {targeted_customers}")
    print(f"Number of Customers: {num_customers:,}")
    print(f"Campaign Cost: ${campaign_cost:,.2f}")
    print(f"Expected Responders: {expected_responders:.0f}")
    print(f"Expected Converters: {expected_converters:.0f}")
    print(f"Expected Revenue: ${expected_revenue:,.2f}")
    print(f"Estimated ROI: {roi:.1f}%")
    
    return roi

def export_results_to_csv(results, output_dir='output/'):
    """Export all analysis results to CSV files"""
    import os
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Export main datasets
    results['customers'].to_csv(f'{output_dir}customers.csv', index=False)
    results['products'].to_csv(f'{output_dir}products.csv', index=False)
    results['transactions'].to_csv(f'{output_dir}transactions.csv', index=False)
    results['rfm'].to_csv(f'{output_dir}rfm_analysis.csv', index=False)
    results['clv_data'].to_csv(f'{output_dir}customer_lifetime_value.csv', index=False)
    results['churn_features'].to_csv(f'{output_dir}churn_features.csv', index=False)
    results['association_rules'].to_csv(f'{output_dir}association_rules.csv', index=False)
    
    print(f"All results exported to '{output_dir}' directory")

# =============================================================================
# EXAMPLE USAGE AND TESTING
# =============================================================================

if __name__ == "__main__":
    # Run the complete analytics pipeline
    results = main()
    
    # Example: Create customer scorecard for customer ID 1
    print("\n" + "="*60)
    print("EXAMPLE: CUSTOMER SCORECARD")
    create_customer_scorecard(1, results)
    
    # Example: Predict next purchase date
    print("\n" + "="*60)
    print("EXAMPLE: NEXT PURCHASE PREDICTION")
    next_purchase = predict_next_purchase_date(1, results)
    print(f"Predicted next purchase date for Customer 1: {next_purchase}")
    
    # Example: Calculate campaign ROI
    print("\n" + "="*60)
    print("EXAMPLE: CAMPAIGN ROI CALCULATION")
    campaign_roi = calculate_campaign_roi(10000, 'Champions', results)
    
    # Export results
    print("\n" + "="*60)
    print("EXPORTING RESULTS")
    export_results_to_csv(results)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)

# =============================================================================
# INTERACTIVE ANALYSIS FUNCTIONS
# =============================================================================

def interactive_customer_analysis(results):
    """Interactive function to analyze specific customers"""
    while True:
        try:
            customer_id = int(input("\nEnter Customer ID to analyze (0 to exit): "))
            if customer_id == 0:
                break
            
            if customer_id in results['customers']['CustomerID'].values:
                create_customer_scorecard(customer_id, results)
                
                # Additional analysis options
                print("\nAdditional Analysis Options:")
                print("1. Predict next purchase date")
                print("2. View purchase history")
                print("3. Compare with segment averages")
                
                choice = input("Select option (1-3, or press Enter to continue): ")
                
                if choice == '1':
                    next_purchase = predict_next_purchase_date(customer_id, results)
                    print(f"Predicted next purchase: {next_purchase}")
                    
                elif choice == '2':
                    customer_transactions = results['transactions'][
                        results['transactions']['CustomerID'] == customer_id
                    ].sort_values('OrderDate')
                    print("\nPurchase History:")
                    for _, transaction in customer_transactions.iterrows():
                        print(f"Date: {transaction['OrderDate'].strftime('%Y-%m-%d')}, "
                              f"Amount: ${transaction['TotalAmount']:.2f}")
                
                elif choice == '3':
                    customer_rfm = results['rfm'][results['rfm']['CustomerID'] == customer_id].iloc[0]
                    segment = customer_rfm['Segment']
                    segment_avg = results['rfm'][results['rfm']['Segment'] == segment][
                        ['Recency', 'Frequency', 'Monetary']].mean()
                    customer_values = customer_rfm[['Recency', 'Frequency', 'Monetary']]
                    
                    print(f"\nComparison with {segment} segment averages:")
                    print(f"{'Metric':<12} {'Customer':<12} {'Segment Avg':<12} {'Difference':<12}")
                    print("-" * 48)
                    for metric in ['Recency', 'Frequency', 'Monetary']:
                        diff = customer_values[metric] - segment_avg[metric]
                        print(f"{metric:<12} {customer_values[metric]:<12.1f} "
                              f"{segment_avg[metric]:<12.1f} {diff:<12.1f}")
            else:
                print(f"Customer ID {customer_id} not found!")
                
        except ValueError:
            print("Please enter a valid customer ID (number)")
        except KeyboardInterrupt:
            print("\nExiting...")
            break

def segment_deep_dive(results):
    """Deep dive analysis into customer segments"""
    rfm = results['rfm']
    clv_data = results['clv_data']
    transactions = results['transactions']
    
    print("\nCUSTOMER SEGMENT DEEP DIVE ANALYSIS")
    print("=" * 50)
    
    for segment in rfm['Segment'].unique():
        segment_customers = rfm[rfm['Segment'] == segment]['CustomerID'].tolist()
        segment_clv = clv_data[clv_data['CustomerID'].isin(segment_customers)]
        segment_transactions = transactions[transactions['CustomerID'].isin(segment_customers)]
        
        print(f"\n{segment.upper()} SEGMENT:")
        print(f"Number of customers: {len(segment_customers)}")
        print(f"Average CLV: ${segment_clv['CLV'].mean():.2f}")
        print(f"Total revenue contribution: ${segment_transactions['TotalAmount'].sum():.2f}")
        print(f"Average order frequency: {segment_transactions.groupby('CustomerID')['TransactionID'].count().mean():.1f}")
        print(f"Revenue per customer: ${segment_transactions['TotalAmount'].sum() / len(segment_customers):.2f}")
        
        # Recommended actions
        if segment == 'Champions':
            print("🎯 Recommended Actions: VIP treatment, exclusive offers, referral programs")
        elif segment == 'Loyal Customers':
            print("🎯 Recommended Actions: Loyalty rewards, personalized recommendations")
        elif segment == 'At Risk':
            print("🎯 Recommended Actions: Win-back campaigns, satisfaction surveys, discounts")
        elif segment == 'Lost':
            print("🎯 Recommended Actions: Aggressive win-back offers, re-engagement campaigns")
        else:
            print("🎯 Recommended Actions: Standard marketing, conversion optimization")

# Additional function to run interactive analysis
def run_interactive_analysis():
    """Run interactive analysis session"""
    print("Loading analytics results...")
    results = main()
    
    while True:
        print("\n" + "="*50)
        print("INTERACTIVE E-COMMERCE ANALYTICS")
        print("="*50)
        print("1. Analyze specific customer")
        print("2. Segment deep dive")
        print("3. Campaign ROI calculator")
        print("4. Export all results")
        print("5. Exit")
        
        choice = input("\nSelect option (1-5): ")
        
        if choice == '1':
            interactive_customer_analysis(results)
        elif choice == '2':
            segment_deep_dive(results)
        elif choice == '3':
            segment = input("Enter target segment (Champions/Loyal Customers/At Risk/Lost): ")
            try:
                cost = float(input("Enter campaign cost: $"))
                calculate_campaign_roi(cost, segment, results)
            except ValueError:
                print("Please enter a valid cost amount")
        elif choice == '4':
            export_results_to_csv(results)
        elif choice == '5':
            print("Thank you for using E-commerce Analytics!")
            break
        else:
            print("Invalid option. Please try again.")

# To run interactive analysis, uncomment the line below:
# run_interactive_analysis()
