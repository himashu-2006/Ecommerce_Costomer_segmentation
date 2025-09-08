from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
import pandas as pd

def run_kmeans(X, n_clusters):
    model = KMeans(n_clusters=n_clusters, random_state=42)
    labels = model.fit_predict(X)
    return labels, model

def run_hierarchical(X, n_clusters):
    Z = linkage(X, method='ward')
    labels = fcluster(Z, n_clusters, criterion='maxclust')
    return labels, Z
