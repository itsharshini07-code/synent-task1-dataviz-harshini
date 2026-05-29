# ======================================
# TASK 6 - CUSTOMER SEGMENTATION
# ======================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ======================================
# CREATE SAMPLE CUSTOMER DATA
# ======================================

data = {
    'Annual Income': [15,16,17,18,19,60,62,65,70,72,
                      20,22,24,25,27,80,82,85,88,90],

    'Spending Score': [39,40,41,42,43,50,52,55,58,60,
                       80,82,83,85,88,20,22,24,25,28]
}

df = pd.DataFrame(data)

print(df.head())

# ======================================
# SCALE DATA
# ======================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

# ======================================
# ELBOW METHOD
# ======================================

wcss = []

for i in range(1, 6):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# ======================================
# APPLY KMEANS
# ======================================

kmeans = KMeans(n_clusters=3, random_state=42)

df['Cluster'] = kmeans.fit_predict(X_scaled)

# ======================================
# VISUALIZATION
# ======================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x='Annual Income',
    y='Spending Score',
    hue='Cluster',
    data=df,
    palette='Set1',
    s=100
)

plt.title('Customer Segmentation')

plt.show()

print("\nTASK 6 COMPLETED SUCCESSFULLY!")