# ==============================
# TASK 2 - DATA VISUALIZATION
# ==============================

from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Rename columns
df.columns = [
    'sepal_length',
    'sepal_width',
    'petal_length',
    'petal_width',
    'species'
]

# Convert species numbers to names
species_names = {
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
}

df['species'] = df['species'].map(species_names)

# ==============================
# CREATE MULTIPLE GRAPHS
# ==============================

fig, axes = plt.subplots(2, 2, figsize=(14,10))

# 1 Histogram
axes[0,0].hist(df['petal_length'], bins=20)
axes[0,0].set_title('Petal Length Distribution')

# 2 Scatter Plot
sns.scatterplot(
    x='sepal_length',
    y='petal_length',
    hue='species',
    data=df,
    ax=axes[0,1]
)

axes[0,1].set_title('Sepal vs Petal Length')

# 3 Bar Chart
avg_sepal = df.groupby('species')['sepal_length'].mean()

avg_sepal.plot(
    kind='bar',
    ax=axes[1,0]
)

axes[1,0].set_title('Average Sepal Length')

# 4 Box Plot
sns.boxplot(
    x='species',
    y='petal_width',
    data=df,
    ax=axes[1,1]
)

axes[1,1].set_title('Petal Width Comparison')
plt.subplots_adjust(wspace=0.3, hspace=0.4)
plt.tight_layout()

# Show all graphs together
plt.show()

print("\nProject Completed Successfully!")