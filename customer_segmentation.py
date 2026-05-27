import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# Load Dataset
# ==========================================

# Get current script location
script_dir = Path(__file__).resolve().parent

# Go to data folder
data_root = script_dir.parent / "data"

# Find CSV file
csv_candidates = list(data_root.rglob("Mall_Customers.csv"))

if not csv_candidates:
    raise FileNotFoundError(
        f"Could not find Mall_Customers.csv under {data_root}"
    )

# Select CSV path
csv_path = csv_candidates[-1]

# Read dataset
df = pd.read_csv(csv_path)

print("Dataset Loaded Successfully")
print(df.head())


# ==========================================
# Feature Selection
# ==========================================

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

print("\nSelected Features:")
print(X.head())


# ==========================================
# Feature Scaling
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed")


# ==========================================
# 1. Age Distribution Graph
# ==========================================

plt.figure(figsize=(8,5))

sns.histplot(df['Age'], bins=20)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Count")

plt.show()


# ==========================================
# 2. Income Distribution Graph
# ==========================================

plt.figure(figsize=(8,5))

sns.histplot(df['Annual Income (k$)'], bins=20)

plt.title("Income Distribution")

plt.xlabel("Annual Income")

plt.ylabel("Count")

plt.show()


# ==========================================
# 3. Spending Score Distribution
# ==========================================

plt.figure(figsize=(8,5))

sns.histplot(df['Spending Score (1-100)'], bins=20)

plt.title("Spending Score Distribution")

plt.xlabel("Spending Score")

plt.ylabel("Count")

plt.show()


# ==========================================
# 4. Genre Distribution
# ==========================================

plt.figure(figsize=(6,5))

sns.countplot(x='Genre', data=df)

plt.title("Genre Distribution")

plt.xlabel("Genre")

plt.ylabel("Count")

plt.show()


# ==========================================
# 5. Elbow Method
# ==========================================

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.show()


# ==========================================
# 6. KMeans Clustering
# ==========================================

kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42
)

# Predict clusters
df['Cluster'] = kmeans.fit_predict(X_scaled)

print("\nClustering Completed")


# ==========================================
# 7. Customer Segmentation Graph
# ==========================================

plt.figure(figsize=(10,7))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    data=df,
    s=100
)

plt.title("Customer Segments")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score (1-100)")

plt.show()


# ==========================================
# 8. Cluster Analysis
# ==========================================

cluster_analysis = df.groupby('Cluster').mean(numeric_only=True)

print("\nCluster Analysis:")
print(cluster_analysis)


# ==========================================
# 9. Save Output CSV
# ==========================================

output_path = data_root / "customer_segments_output.csv"

df.to_csv(output_path, index=False)

print("\nCustomer Segmentation Completed")

print(f"\nOutput saved to:\n{output_path}")