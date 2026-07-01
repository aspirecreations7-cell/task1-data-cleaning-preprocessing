# ============================================================
# Task 1: Data Cleaning & Preprocessing
# Elevate Labs - AI & ML Internship
# Dataset: Titanic
# Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, Sklearn
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# Set plot style
sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("  TASK 1: DATA CLEANING & PREPROCESSING")
print("  Elevate Labs AI & ML Internship")
print("=" * 60)

# ============================================================
# STEP 1: IMPORT DATASET & BASIC EXPLORATION
# ============================================================
print("\n📌 STEP 1: Import & Explore Dataset")
print("-" * 40)

df = pd.read_csv('titanic.csv')

print(f"✅ Dataset Shape: {df.shape} (rows, columns)")
print(f"\n📋 Column Names:\n{df.columns.tolist()}")
print(f"\n🔢 Data Types:\n{df.dtypes}")
print(f"\n📊 First 5 rows:\n{df.head()}")
print(f"\n📈 Basic Statistics:\n{df.describe()}")

# ============================================================
# STEP 2: HANDLE MISSING VALUES
# ============================================================
print("\n📌 STEP 2: Handle Missing Values")
print("-" * 40)

print("Missing values BEFORE cleaning:")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])

# Plot missing values heatmap
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), yticklabels=False, cbar=True, cmap='viridis')
plt.title('Missing Values Heatmap (Before Cleaning)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('missing_values_heatmap.png', dpi=150)
plt.close()
print("✅ Saved: missing_values_heatmap.png")

# Fix 1: Age → fill with MEDIAN (skewed distribution, median is better)
df['Age'].fillna(df['Age'].median(), inplace=True)
print(f"\n✅ Age: Filled {missing['Age']} nulls with median ({df['Age'].median():.1f})")

# Fix 2: Embarked → fill with MODE (categorical)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
print(f"✅ Embarked: Filled {missing['Embarked']} nulls with mode ('{df['Embarked'].mode()[0]}')")

# Fix 3: Cabin → too many nulls (77%), drop the column
df.drop(columns=['Cabin'], inplace=True)
print(f"✅ Cabin: Dropped (77% missing — not useful)")

# Fix 4: Drop unused columns for ML
df.drop(columns=['PassengerId', 'Name', 'Ticket'], inplace=True)
print(f"✅ Dropped: PassengerId, Name, Ticket (identifiers, not features)")

print("\nMissing values AFTER cleaning:")
print(df.isnull().sum())

# ============================================================
# STEP 3: ENCODE CATEGORICAL FEATURES
# ============================================================
print("\n📌 STEP 3: Encode Categorical Features")
print("-" * 40)

# Label Encoding for 'Sex' (binary: male/female)
le = LabelEncoder()
df['Sex_encoded'] = le.fit_transform(df['Sex'])
print(f"✅ Label Encoding → 'Sex': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# One-Hot Encoding for 'Embarked' (3 categories: S, C, Q)
embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked', drop_first=True)
df = pd.concat([df, embarked_dummies], axis=1)
print(f"✅ One-Hot Encoding → 'Embarked': Created columns {embarked_dummies.columns.tolist()}")

# Drop original categorical columns
df.drop(columns=['Sex', 'Embarked'], inplace=True)
print(f"\n📋 Columns after encoding: {df.columns.tolist()}")

# ============================================================
# STEP 4: OUTLIER DETECTION & REMOVAL
# ============================================================
print("\n📌 STEP 4: Outlier Detection & Removal")
print("-" * 40)

numeric_cols = ['Age', 'Fare', 'SibSp', 'Parch']

# Plot boxplots BEFORE removal
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Boxplots BEFORE Outlier Removal', fontsize=14, fontweight='bold')
for i, col in enumerate(numeric_cols):
    ax = axes[i//2][i%2]
    sns.boxplot(y=df[col], ax=ax, color='salmon')
    ax.set_title(col)
plt.tight_layout()
plt.savefig('boxplots_before.png', dpi=150)
plt.close()
print("✅ Saved: boxplots_before.png")

# IQR Method to remove outliers
def remove_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(df)
    df = df[(df[col] >= lower) & (df[col] <= upper)]
    removed = before - len(df)
    print(f"  {col}: Removed {removed} outliers (range: {lower:.2f} - {upper:.2f})")
    return df

print("\nRemoving outliers using IQR method:")
rows_before = len(df)
for col in ['Fare', 'SibSp', 'Parch']:
    df = remove_outliers_iqr(df, col)

print(f"\n✅ Rows before: {rows_before} → After: {len(df)} (removed {rows_before - len(df)} outlier rows)")

# Plot boxplots AFTER removal
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Boxplots AFTER Outlier Removal', fontsize=14, fontweight='bold')
for i, col in enumerate(numeric_cols):
    ax = axes[i//2][i%2]
    sns.boxplot(y=df[col], ax=ax, color='lightgreen')
    ax.set_title(col)
plt.tight_layout()
plt.savefig('boxplots_after.png', dpi=150)
plt.close()
print("✅ Saved: boxplots_after.png")

# ============================================================
# STEP 5: NORMALIZATION & STANDARDIZATION
# ============================================================
print("\n📌 STEP 5: Normalization & Standardization")
print("-" * 40)

scale_cols = ['Age', 'Fare']

# Min-Max Normalization (scales to 0-1)
scaler_minmax = MinMaxScaler()
df_normalized = df.copy()
df_normalized[scale_cols] = scaler_minmax.fit_transform(df[scale_cols])
print(f"✅ Min-Max Normalization applied to: {scale_cols}")
print(f"   Age range after: {df_normalized['Age'].min():.2f} - {df_normalized['Age'].max():.2f}")
print(f"   Fare range after: {df_normalized['Fare'].min():.2f} - {df_normalized['Fare'].max():.2f}")

# Standard Scaling (mean=0, std=1)
scaler_std = StandardScaler()
df_standardized = df.copy()
df_standardized[scale_cols] = scaler_std.fit_transform(df[scale_cols])
print(f"\n✅ Standardization applied to: {scale_cols}")
print(f"   Age → mean: {df_standardized['Age'].mean():.4f}, std: {df_standardized['Age'].std():.4f}")
print(f"   Fare → mean: {df_standardized['Fare'].mean():.4f}, std: {df_standardized['Fare'].std():.4f}")

# Plot comparison: Original vs Normalized vs Standardized
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
fig.suptitle('Feature Scaling Comparison', fontsize=14, fontweight='bold')

for i, col in enumerate(scale_cols):
    # Original
    axes[0][i].hist(df[col], bins=30, color='steelblue', edgecolor='black')
    axes[0][i].set_title(f'{col} - Original')
    # Normalized
    axes[1][i].hist(df_normalized[col], bins=30, color='orange', edgecolor='black')
    axes[1][i].set_title(f'{col} - Min-Max Normalized')
    # Standardized
    axes[2][i].hist(df_standardized[col], bins=30, color='green', edgecolor='black')
    axes[2][i].set_title(f'{col} - Standardized')

plt.tight_layout()
plt.savefig('feature_scaling_comparison.png', dpi=150)
plt.close()
print("✅ Saved: feature_scaling_comparison.png")

# ============================================================
# STEP 6: FINAL CLEANED DATASET
# ============================================================
print("\n📌 STEP 6: Final Cleaned Dataset")
print("-" * 40)

# Use standardized version as final
df_final = df_standardized.copy()
df_final.to_csv('titanic_cleaned.csv', index=False)

print(f"✅ Final dataset shape: {df_final.shape}")
print(f"✅ Final columns: {df_final.columns.tolist()}")
print(f"✅ Any nulls remaining: {df_final.isnull().sum().sum()}")
print(f"\n📋 Final Dataset Preview:\n{df_final.head()}")
print(f"\n📈 Final Statistics:\n{df_final.describe().round(3)}")

# Correlation heatmap of final dataset
plt.figure(figsize=(10, 8))
sns.heatmap(df_final.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap (Cleaned Dataset)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.close()
print("✅ Saved: correlation_heatmap.png")

print("\n" + "=" * 60)
print("  ✅ TASK 1 COMPLETE! All files saved.")
print("  📁 Files to push to GitHub:")
print("     - task1_data_cleaning.py")
print("     - titanic.csv (original)")
print("     - titanic_cleaned.csv (processed)")
print("     - missing_values_heatmap.png")
print("     - boxplots_before.png")
print("     - boxplots_after.png")
print("     - feature_scaling_comparison.png")
print("     - correlation_heatmap.png")
print("     - README.md")
print("=" * 60)
