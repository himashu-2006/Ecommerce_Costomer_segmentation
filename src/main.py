import pandas as pd
import yaml
from src.preprocess import load_data, preprocess_data
from src.clustering import run_kmeans, run_hierarchical
from src.evaluate import profile_clusters
from src.visualize import plot_dendrogram, plot_clusters

def main():
    # Load config
    with open("config/settings.yaml") as f:
        config = yaml.safe_load(f)

    # Load data
    df = load_data("data/online_retail.csv")
    df = preprocess_data(df)

    # RFM Features
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': 'max',
        'InvoiceNo': 'count',
        'TotalPrice': 'sum'
    }).reset_index()
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

    X = rfm[['Frequency', 'Monetary']]

    # Clustering
    if config['clustering_method'] == "kmeans":
        labels, model = run_kmeans(X, config['n_clusters'])
    else:
        labels, Z = run_hierarchical(X, config['n_clusters'])
        plot_dendrogram(Z, "outputs/dendrogram.png")

    # Profiles
    profile = profile_clusters(rfm, labels)
    profile.to_csv("outputs/cluster_profiles.csv")

    # Visualization
    plot_clusters(rfm, labels, "outputs/clusters.png")

if __name__ == "__main__":
    main()
