import pandas as pd

def profile_clusters(df, labels):
    df['Cluster'] = labels
    profile = df.groupby('Cluster').mean(numeric_only=True)

    return profile
