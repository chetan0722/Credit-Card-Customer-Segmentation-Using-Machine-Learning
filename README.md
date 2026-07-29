# Credit Card Customer Segmentation Using Machine Learning

## Project Overview

This project performs **customer segmentation using unsupervised machine learning techniques** on a credit card customer dataset.

The main objective is to group customers with similar financial and spending behavior into meaningful clusters.

Three clustering algorithms are implemented and compared:

* K-Means Clustering
* Hierarchical Clustering
* DBSCAN

The models are evaluated using the **Silhouette Score**.

---

## Project Workflow

```text
Load Dataset
      ↓
Data Exploration
      ↓
Missing Value Treatment
      ↓
Duplicate Removal
      ↓
Outlier Treatment
      ↓
Feature Selection
      ↓
Feature Scaling
      ↓
K-Means Clustering
      ↓
Elbow Method
      ↓
Silhouette Score
      ↓
Hierarchical Clustering
      ↓
Dendrogram
      ↓
DBSCAN
      ↓
PCA
      ↓
Cluster Visualization
      ↓
Model Comparison
```

---

## Dataset

The project uses the **CC GENERAL.csv** dataset containing credit card customer behavioral information.

The dataset includes features related to:

* Customer balance
* Purchases
* Cash advances
* Credit limit
* Payments
* Purchase frequency
* Cash advance frequency
* Installment purchases
* One-off purchases
* Tenure

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* SciPy
* Jupyter Notebook / Google Colab

---

## Data Preprocessing

Before applying clustering algorithms, several preprocessing steps were performed.

### Missing Values

Missing values were identified and handled before model training.

### Duplicate Values

Duplicate observations were checked and removed where required.

### Outlier Treatment

The **Interquartile Range (IQR)** method was used to identify and remove extreme observations.

### Feature Scaling

Since clustering algorithms rely heavily on distance calculations, features were standardized using:

```python
StandardScaler()
```

This transforms features to comparable scales.

---

# K-Means Clustering

K-Means clustering was used to divide customers into groups based on similarities in their credit card behavior.

K-Means++ initialization was used to improve initial centroid selection.

```python
KMeans(
    n_clusters=k,
    init="k-means++",
    random_state=42,
    n_init=10
)
```

---

## Elbow Method

The **Elbow Method** was used to analyze the appropriate number of clusters.

WCSS (Within-Cluster Sum of Squares) was calculated for different values of K.

The elbow point represents a reasonable trade-off between the number of clusters and cluster compactness.

---

## Silhouette Score

Silhouette Score was used to evaluate clustering quality.

The score ranges approximately from:

```text
-1 → Poor clustering
 0 → Overlapping clusters
+1 → Well-separated clusters
```

---

# Hierarchical Clustering

Agglomerative Hierarchical Clustering was also implemented.

Ward linkage was used:

```python
AgglomerativeClustering(
    n_clusters=k,
    linkage="ward"
)
```

A **Dendrogram** was generated to visualize the hierarchical relationships between observations.

---

# DBSCAN

DBSCAN was implemented as a density-based clustering approach.

Its primary parameters are:

```text
eps
min_samples
```

Unlike K-Means, DBSCAN does not require the number of clusters to be specified beforehand and can identify observations as noise.

---

# PCA — Principal Component Analysis

PCA was used for dimensionality reduction and visualization.

The high-dimensional customer data was transformed into two principal components:

```text
Original Features
       ↓
      PCA
       ↓
PC1 + PC2
```

This makes it possible to visualize customer clusters in a two-dimensional plot.

---

# Model Comparison

The clustering algorithms produced the following Silhouette Scores:

| Model                   | Silhouette Score |
| ----------------------- | ---------------: |
| K-Means                 |         0.237597 |
| Hierarchical Clustering |         0.192056 |
| DBSCAN                  |         0.213374 |

Among the tested configurations, **K-Means achieved the highest Silhouette Score**.

However, the relatively low scores indicate that the customer groups are not strongly separated, and additional feature engineering or hyperparameter tuning may improve the segmentation.

---

## Key Learnings

This project demonstrates:

* Unsupervised Machine Learning
* Customer Segmentation
* Data Cleaning
* Outlier Treatment
* Feature Scaling
* K-Means Clustering
* K-Means++ Initialization
* WCSS
* Elbow Method
* Silhouette Score
* Hierarchical Clustering
* Dendrogram
* DBSCAN
* PCA
* Cluster Visualization
* Clustering Model Comparison

---

## Project Structure

```text
Credit-Card-Customer-Segmentation/
│
├── CC GENERAL.csv
├── customer_segmentation.ipynb
├── README.md
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn scipy
```

Run the notebook using Jupyter Notebook or Google Colab.

---

## Future Improvements

Possible improvements include:

* Log transformation for highly skewed financial features
* Better feature engineering
* DBSCAN parameter optimization
* Automatic selection of optimal K
* Additional clustering algorithms
* Cluster profiling and business interpretation
* Interactive Streamlit dashboard

---

## Conclusion

This project compared multiple unsupervised machine learning algorithms for credit card customer segmentation.

Based on the current preprocessing and model configurations, **K-Means produced the highest Silhouette Score of 0.237597**.

The project demonstrates an end-to-end clustering workflow, from data preprocessing and feature scaling to dimensionality reduction, clustering, visualization, and model evaluation.
