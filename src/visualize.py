import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

def plot_dendrogram(Z, path):
    plt.figure(figsize=(10, 6))
    dendrogram(Z)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.savefig(path)
    plt.close()

def plot_clusters(df, labels, path):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=df['Frequency'], y=df['Monetary'], hue=labels, palette="tab10")
    plt.title("Customer Segments")
    plt.savefig(path)
    plt.close()
