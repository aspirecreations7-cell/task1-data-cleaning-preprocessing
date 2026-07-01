# Task 1: Data Cleaning & Preprocessing
### Elevate Labs — AI & ML Internship

---

## 🎯 Objective
Clean and prepare raw Titanic data for Machine Learning using Python.

---

## 🛠️ Tools Used
- **Python 3**
- **Pandas** — data manipulation
- **NumPy** — numerical operations
- **Matplotlib / Seaborn** — visualizations
- **Scikit-learn** — encoding & scaling

---

## 📋 Steps Performed

### 1. Import & Explore Dataset
- Loaded Titanic dataset (891 rows × 12 columns)
- Explored data types, shape, and basic statistics
- Identified missing values

### 2. Handle Missing Values
| Column | Issue | Solution |
|--------|-------|----------|
| Age | 177 nulls (19.9%) | Filled with **median** (28.0) |
| Cabin | 687 nulls (77.1%) | **Dropped** column |
| Embarked | 2 nulls (0.2%) | Filled with **mode** ('S') |

### 3. Categorical Encoding
- **Label Encoding** → `Sex` (binary: male=1, female=0)
- **One-Hot Encoding** → `Embarked` (3 categories: S, C, Q)
- Dropped: `PassengerId`, `Name`, `Ticket` (non-features)

### 4. Outlier Detection & Removal
- Used **IQR Method** (Q1 - 1.5×IQR to Q3 + 1.5×IQR)
- Visualized with boxplots before and after
- Removed 284 outlier rows → Final: 607 clean rows

### 5. Feature Scaling
- **Min-Max Normalization** → scales to [0, 1]
- **Standardization** → mean=0, std=1
- Applied to: `Age`, `Fare`

---

## 📊 Visualizations Generated
| File | Description |
|------|-------------|
| `missing_values_heatmap.png` | Heatmap of null values before cleaning |
| `boxplots_before.png` | Outlier visualization before removal |
| `boxplots_after.png` | Outlier visualization after removal |
| `feature_scaling_comparison.png` | Original vs Normalized vs Standardized |
| `correlation_heatmap.png` | Feature correlation in cleaned dataset |

---

## 📁 File Structure
```
📦 task1-data-cleaning/
 ┣ 📄 task1_data_cleaning.py   ← Main script
 ┣ 📄 titanic.csv              ← Original dataset
 ┣ 📄 titanic_cleaned.csv      ← Final cleaned dataset
 ┣ 🖼️ missing_values_heatmap.png
 ┣ 🖼️ boxplots_before.png
 ┣ 🖼️ boxplots_after.png
 ┣ 🖼️ feature_scaling_comparison.png
 ┣ 🖼️ correlation_heatmap.png
 ┗ 📄 README.md
```

---

## 💡 Key Learnings
- **Missing data types**: MCAR, MAR, MNAR — each needs different treatment
- **Median > Mean** for skewed distributions like Age
- **Label Encoding** for binary, **One-Hot** for multi-class categoricals
- **IQR method** is robust for outlier detection without assuming normality
- **Normalization** better for bounded algorithms (KNN, Neural Nets)
- **Standardization** better for algorithms assuming normal distribution (SVM, Linear Regression)
- Preprocessing can improve model accuracy by 10–30%

---

## 🔗 Dataset Source
[Titanic Dataset — DataScienceDojo](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
