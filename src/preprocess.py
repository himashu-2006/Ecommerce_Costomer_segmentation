import pandas as pd
import os

def load_data(path="data/online Retail.csv"):
    """
    Load dataset from given path.
    Default: data/Online Retail.csv
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Dataset not found at {path}")
    return pd.read_csv(path, encoding="unicode_escape")

def preprocess_data(df):
    """
    Clean and preprocess Online Retail dataset.
    """
    # Drop missing Customer IDs
    df = df.dropna(subset=["CustomerID"])

    # Remove negative or zero quantities
    df = df[df["Quantity"] > 0]

    # Remove invalid or zero prices
    df = df[df["UnitPrice"] > 0]

    # Add total price column
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    return df

if __name__ == "__main__":
    # Run preprocessing directly
    raw_df = load_data()
    clean_df = preprocess_data(raw_df)
    clean_df.to_csv("data/cleaned_retail.csv", index=False)
    print("✅ Preprocessing complete. Saved to data/cleaned_retail.csv")
