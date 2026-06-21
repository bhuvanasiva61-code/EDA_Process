# ============================================
# COMPREHENSIVE EDA PROCESS IN PYTHON
# ============================================

# 1. IMPORT NECESSARY LIBRARIES
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# For statistical tests and advanced visualizations
from scipy import stats
from scipy.stats import norm, skew, kurtosis
import plotly.express as px
import plotly.graph_objects as go

# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ============================================
# 2. LOAD AND UNDERSTAND THE DATA
# ============================================

def load_and_explore_data(file_path, file_type='csv', **kwargs):
    """
    Load data and perform initial exploration
    
    Parameters:
    -----------
    file_path : str
        Path to the data file
    file_type : str
        'csv', 'excel', or 'json'
    **kwargs : additional arguments for pd.read_csv() etc.
    """
    
    # Load data based on file type
    if file_type == 'csv':
        df = pd.read_csv(file_path, **kwargs)
    elif file_type == 'excel':
        df = pd.read_excel(file_path, **kwargs)
    elif file_type == 'json':
        df = pd.read_json(file_path, **kwargs)
    else:
        raise ValueError("File type not supported. Use 'csv', 'excel', or 'json'")
    
    # Basic information
    print("="*50)
    print("DATA OVERVIEW")
    print("="*50)
    print(f"Dataset Shape: {df.shape}")
    print(f"Number of Rows: {df.shape[0]}")
    print(f"Number of Columns: {df.shape[1]}")
    print("\n")
    
    print("="*50)
    print("FIRST 5 ROWS")
    print("="*50)
    print(df.head())
    print("\n")
    
    print("="*50)
    print("LAST 5 ROWS")
    print("="*50)
    print(df.tail())
    print("\n")
    
    print("="*50)
    print("COLUMN INFORMATION")
    print("="*50)
    print(df.info())
    print("\n")
    
    return df

# ============================================
# 3. DATA CLEANING AND PREPROCESSING
# ============================================

def clean_data(df):
    """
    Perform data cleaning operations
    """
    print("="*50)
    print("DATA CLEANING")
    print("="*50)
    
    # Check for missing values
    print("\nMissing Values:")
    missing_values = df.isnull().sum()
    missing_percentage = (df.isnull().sum() / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_values,
        'Missing Percentage': missing_percentage
    })
    print(missing_df[missing_df['Missing Count'] > 0])
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicates}")
    
    # Check data types
    print("\nData Types:")
    print(df.dtypes)
    
    # Descriptive statistics
    print("\nDescriptive Statistics for Numerical Columns:")
    print(df.describe())
    
    return missing_df

# ============================================
# 4. HANDLE MISSING VALUES
# ============================================

def handle_missing_values(df, strategy='auto'):
    """
    Handle missing values with different strategies
    
    Parameters:
    -----------
    strategy : str
        'auto' - automatically decide based on column type and missing %
        'drop' - drop rows with missing values
        'fill_mean' - fill with mean (numerical only)
        'fill_median' - fill with median (numerical only)
        'fill_mode' - fill with mode (categorical only)
        'fill_zero' - fill with 0
        'fill_forward' - forward fill
        'fill_backward' - backward fill
    """
    
    print("="*50)
    print("HANDLING MISSING VALUES")
    print("="*50)
    
    df_cleaned = df.copy()
    
    if strategy == 'drop':
        df_cleaned = df_cleaned.dropna()
        print(f"Rows after dropping missing values: {len(df_cleaned)}")
    
    elif strategy == 'auto':
        for column in df_cleaned.columns:
            missing_pct = (df_cleaned[column].isnull().sum() / len(df_cleaned)) * 100
            
            if missing_pct > 0:
                if missing_pct > 50:
                    df_cleaned = df_cleaned.drop(columns=[column])
                    print(f"Dropped column '{column}' (>{missing_pct:.1f}% missing)")
                
                elif df_cleaned[column].dtype in ['float64', 'int64']:
                    if df_cleaned[column].skew() > 1:
                        df_cleaned[column].fillna(df_cleaned[column].median(), inplace=True)
                        print(f"Filled missing in '{column}' with median")
                    else:
                        df_cleaned[column].fillna(df_cleaned[column].mean(), inplace=True)
                        print(f"Filled missing in '{column}' with mean")
                else:
                    df_cleaned[column].fillna(df_cleaned[column].mode()[0], inplace=True)
                    print(f"Filled missing in '{column}' with mode")
    
    elif strategy == 'fill_mean':
        for column in df_cleaned.select_dtypes(include=['float64', 'int64']):
            df_cleaned[column].fillna(df_cleaned[column].mean(), inplace=True)
    
    elif strategy == 'fill_median':
        for column in df_cleaned.select_dtypes(include=['float64', 'int64']):
            df_cleaned[column].fillna(df_cleaned[column].median(), inplace=True)
    
    elif strategy == 'fill_mode':
        for column in df_cleaned.columns:
            df_cleaned[column].fillna(df_cleaned[column].mode()[0], inplace=True)
    
    elif strategy == 'fill_zero':
        df_cleaned = df_cleaned.fillna(0)
    
    else:
        print("Strategy not recognized. No changes made.")
    
    return df_cleaned

# ============================================
# 5. UNIVARIATE ANALYSIS
# ============================================

def univariate_analysis(df):
    """
    Perform univariate analysis for all columns
    """
    print("="*50)
    print("UNIVARIATE ANALYSIS")
    print("="*50)
    
    numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    # Numerical columns analysis
    print("\nNumerical Columns Analysis:")
    for col in numerical_cols:
        print(f"\n--- {col} ---")
        print(f"Mean: {df[col].mean():.2f}")
        print(f"Median: {df[col].median():.2f}")
        print(f"Mode: {df[col].mode()[0]:.2f}")
        print(f"Std: {df[col].std():.2f}")
        print(f"Skewness: {df[col].skew():.2f}")
        print(f"Kurtosis: {df[col].kurtosis():.2f}")
        print(f"Min: {df[col].min():.2f}")
        print(f"Max: {df[col].max():.2f}")
        print(f"25th percentile: {df[col].quantile(0.25):.2f}")
        print(f"75th percentile: {df[col].quantile(0.75):.2f}")
        print(f"IQR: {df[col].quantile(0.75) - df[col].quantile(0.25):.2f}")
    
    # Categorical columns analysis
    print("\nCategorical Columns Analysis:")
    for col in categorical_cols:
        print(f"\n--- {col} ---")
        print(f"Unique values: {df[col].nunique()}")
        print(f"Most frequent: {df[col].mode()[0]}")
        print(f"Value counts:\n{df[col].value_counts().head()}")
    
    return numerical_cols, categorical_cols

# ============================================
# 6. VISUALIZATION FUNCTIONS
# ============================================

def create_visualizations(df, numerical_cols, categorical_cols):
    """
    Create comprehensive visualizations
    """
    print("="*50)
    print("CREATING VISUALIZATIONS")
    print("="*50)
    
    # Set up the figure
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Histograms for numerical columns
    for i, col in enumerate(numerical_cols[:6]):  # Limit to 6 columns
        plt.subplot(4, 4, i+1)
        sns.histplot(df[col], kde=True, bins=30)
        plt.title(f'Distribution of {col}')
        plt.xlabel(col)
        plt.ylabel('Frequency')
    
    plt.tight_layout()
    plt.show()
    
    # 2. Box plots for numerical columns (outlier detection)
    fig, axes = plt.subplots(1, min(len(numerical_cols), 3), figsize=(15, 5))
    if len(numerical_cols) == 1:
        axes = [axes]
    for i, col in enumerate(numerical_cols[:3]):
        sns.boxplot(y=df[col], ax=axes[i])
        axes[i].set_title(f'Boxplot of {col}')
    plt.tight_layout()
    plt.show()
    
    # 3. Bar plots for categorical columns
    if len(categorical_cols) > 0:
        fig, axes = plt.subplots(1, min(len(categorical_cols), 3), figsize=(15, 5))
        if len(categorical_cols) == 1:
            axes = [axes]
        for i, col in enumerate(categorical_cols[:3]):
            df[col].value_counts().head(10).plot(kind='bar', ax=axes[i])
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Count')
        plt.tight_layout()
        plt.show()
    
    # 4. Correlation heatmap
    if len(numerical_cols) > 1:
        plt.figure(figsize=(12, 10))
        correlation_matrix = df[numerical_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
                    center=0, fmt='.2f', square=True)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.show()
        
        # 5. Pairplot (if not too many columns)
        if len(numerical_cols) <= 5:
            sns.pairplot(df[numerical_cols])
            plt.show()
    
    # 6. Interactive visualizations with Plotly
    if len(numerical_cols) >= 2:
        # Scatter matrix
        fig = px.scatter_matrix(df[numerical_cols], 
                               title="Scatter Matrix of Numerical Features")
        fig.show()
    
    # 7. Outlier detection using IQR
    print("\nOutlier Detection using IQR:")
    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        print(f"{col}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.2f}%)")
    
    # 8. Time series plot (if date column exists)
    date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_columns:
        for date_col in date_columns:
            try:
                df[date_col] = pd.to_datetime(df[date_col])
                plt.figure(figsize=(12, 6))
                for num_col in numerical_cols[:3]:
                    plt.plot(df[date_col], df[num_col], label=num_col)
                plt.title(f'Time Series Plot by {date_col}')
                plt.xlabel(date_col)
                plt.ylabel('Value')
                plt.legend()
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.show()
            except:
                pass

# ============================================
# 7. BIVARIATE AND MULTIVARIATE ANALYSIS
# ============================================

def bivariate_analysis(df, numerical_cols, categorical_cols):
    """
    Perform bivariate analysis between variables
    """
    print("="*50)
    print("BIVARIATE ANALYSIS")
    print("="*50)
    
    # Numerical vs Numerical
    if len(numerical_cols) >= 2:
        print("\nCorrelation between numerical variables:")
        correlation_matrix = df[numerical_cols].corr()
        
        # Find highly correlated pairs
        high_corr = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                if abs(correlation_matrix.iloc[i, j]) > 0.7:
                    high_corr.append({
                        'Variable 1': correlation_matrix.columns[i],
                        'Variable 2': correlation_matrix.columns[j],
                        'Correlation': correlation_matrix.iloc[i, j]
                    })
        
        if high_corr:
            print("\nHighly correlated pairs (|r| > 0.7):")
            for pair in high_corr:
                print(f"{pair['Variable 1']} - {pair['Variable 2']}: {pair['Correlation']:.2f}")
        
        # Scatter plots for numerical pairs
        if len(numerical_cols) >= 2:
            fig, axes = plt.subplots(1, min(3, len(numerical_cols)-1), figsize=(15, 5))
            if len(numerical_cols) == 2:
                axes = [axes]
            for i in range(min(3, len(numerical_cols)-1)):
                sns.scatterplot(data=df, x=numerical_cols[i], y=numerical_cols[i+1], ax=axes[i])
                axes[i].set_title(f'{numerical_cols[i]} vs {numerical_cols[i+1]}')
            plt.tight_layout()
            plt.show()
    
    # Categorical vs Numerical
    if len(categorical_cols) > 0 and len(numerical_cols) > 0:
        print("\nCategorical vs Numerical Analysis:")
        fig, axes = plt.subplots(1, min(3, len(categorical_cols)), figsize=(15, 5))
        if len(categorical_cols) == 1:
            axes = [axes]
        for i, cat_col in enumerate(categorical_cols[:3]):
            for num_col in numerical_cols[:1]:
                sns.boxplot(data=df, x=cat_col, y=num_col, ax=axes[i])
                axes[i].set_title(f'{num_col} by {cat_col}')
                axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=45)
        plt.tight_layout()
        plt.show()
    
    # Categorical vs Categorical
    if len(categorical_cols) >= 2:
        print("\nCategorical vs Categorical Analysis:")
        fig, axes = plt.subplots(1, min(3, len(categorical_cols)-1), figsize=(15, 5))
        if len(categorical_cols) == 2:
            axes = [axes]
        for i in range(min(3, len(categorical_cols)-1)):
            contingency = pd.crosstab(df[categorical_cols[i]], df[categorical_cols[i+1]])
            contingency.plot(kind='bar', ax=axes[i], stacked=True)
            axes[i].set_title(f'{categorical_cols[i]} vs {categorical_cols[i+1]}')
            axes[i].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

# ============================================
# 8. STATISTICAL TESTS
# ============================================

def statistical_tests(df, numerical_cols, categorical_cols):
    """
    Perform statistical tests
    """
    print("="*50)
    print("STATISTICAL TESTS")
    print("="*50)
    
    # Normality tests
    print("\nNormality Tests (Shapiro-Wilk):")
    for col in numerical_cols[:5]:  # Limit to 5 columns
        stat, p_value = stats.shapiro(df[col].dropna())
        print(f"{col}: p-value = {p_value:.4f} {'(Normal)' if p_value > 0.05 else '(Not Normal)'}")
    
    # T-test or ANOVA for categorical vs numerical
    if len(categorical_cols) > 0 and len(numerical_cols) > 0:
        print("\nGroup Comparisons:")
        for cat_col in categorical_cols[:2]:
            for num_col in numerical_cols[:2]:
                groups = [group[num_col].values for name, group in df.groupby(cat_col)]
                if len(groups) == 2:
                    stat, p_value = stats.ttest_ind(groups[0], groups[1])
                    print(f"{num_col} by {cat_col}: t-test p-value = {p_value:.4f}")
                elif len(groups) > 2:
                    stat, p_value = stats.f_oneway(*groups)
                    print(f"{num_col} by {cat_col}: ANOVA p-value = {p_value:.4f}")

# ============================================
# 9. FEATURE ENGINEERING SUGGESTIONS
# ============================================

def feature_engineering_suggestions(df, numerical_cols, categorical_cols):
    """
    Provide feature engineering suggestions
    """
    print("="*50)
    print("FEATURE ENGINEERING SUGGESTIONS")
    print("="*50)
    
    suggestions = []
    
    # 1. Create new features from dates
    date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_columns:
        suggestions.append(f"Extract year, month, day, dayofweek from {date_columns}")
    
    # 2. Create interaction features
    if len(numerical_cols) >= 2:
        suggestions.append(f"Create interaction features between highly correlated numerical columns")
    
    # 3. Binning for numerical columns
    for col in numerical_cols:
        if df[col].nunique() > 10:
            suggestions.append(f"Create bins for {col} (e.g., low, medium, high)")
    
    # 4. Encoding for categorical columns
    for col in categorical_cols:
        if df[col].nunique() <= 5:
            suggestions.append(f"One-hot encode {col}")
        elif df[col].nunique() > 5:
            suggestions.append(f"Use label encoding or target encoding for {col}")
    
    # 5. Scaling
    if len(numerical_cols) > 0:
        if any(df[col].max() > 100 for col in numerical_cols):
            suggestions.append("Scale numerical features using StandardScaler or MinMaxScaler")
    
    # Print suggestions
    for i, suggestion in enumerate(suggestions, 1):
        print(f"{i}. {suggestion}")

# ============================================
# 10. MAIN EDA PIPELINE
# ============================================

def run_eda_pipeline(file_path, file_type='csv', **kwargs):
    """
    Main EDA pipeline function
    """
    print("\n" + "="*50)
    print("STARTING EDA PIPELINE")
    print("="*50 + "\n")
    
    # Step 1: Load data
    df = load_and_explore_data(file_path, file_type, **kwargs)
    
    # Step 2: Data cleaning
    missing_df = clean_data(df)
    
    # Step 3: Handle missing values
    df_cleaned = handle_missing_values(df, strategy='auto')
    
    # Step 4: Univariate analysis
    numerical_cols, categorical_cols = univariate_analysis(df_cleaned)
    
    # Step 5: Visualizations
    create_visualizations(df_cleaned, numerical_cols, categorical_cols)
    
    # Step 6: Bivariate analysis
    bivariate_analysis(df_cleaned, numerical_cols, categorical_cols)
    
    # Step 7: Statistical tests
    statistical_tests(df_cleaned, numerical_cols, categorical_cols)
    
    # Step 8: Feature engineering suggestions
    feature_engineering_suggestions(df_cleaned, numerical_cols, categorical_cols)
    
    print("\n" + "="*50)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("="*50)
    
    return df_cleaned

# ============================================
# 11. EXAMPLE USAGE
# ============================================

if __name__ == "__main__":
    # Example 1: Using the complete pipeline
    # df_cleaned = run_eda_pipeline('your_dataset.csv', file_type='csv')
    
    # Example 2: Using individual functions
    # df = load_and_explore_data('your_dataset.csv')
    # clean_data(df)
    # df_cleaned = handle_missing_values(df, strategy='auto')
    # numerical_cols, categorical_cols = univariate_analysis(df_cleaned)
    # create_visualizations(df_cleaned, numerical_cols, categorical_cols)
    # bivariate_analysis(df_cleaned, numerical_cols, categorical_cols)
    
    print("EDA Pipeline is ready to use!")
    print("Uncomment the example code and provide your dataset path.")