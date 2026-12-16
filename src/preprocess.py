import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler , MinMaxScaler

def preprocess(df, scaler="Standard", test_size=0.2, seed=42):
    """ return (train_df, test_df). the scaler is fitted on training data only."""
    df= df.drop_duplicates().dropna()
    X=df.drop(columns=["target"])
    y=df["target"]
    X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=test_size, random_state=seed, stratify=y)
    if scaler !="None":
        sc=StandardScaler() if scaler == "Standard" else MinMaxScaler()
        cols=X_train.columns
        X_train = pd.DataFrame(sc.fit_transform(X_train), columns=cols, index=X_train.index)
        X_test = pd.DataFrame(sc.transform(X_test), columns=cols, index=X_test.index)
        return X_train.assign(target=y_train), X_test.assign(target=y_test)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/dataset.csv")
    p.add_argument("--output", default="data/processed")
    p.add_argument("--scaler", default="Standard", choices=["Standard", "MinMax", "None"])
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    os.makedirs(a.output, exist_ok=True)
    train, test = preprocess(pd.read_csv(a.input), a.scaler, a.test_size)
    train.to_csv(f"{a.output}/train.csv", index=False)
    test.to_csv(f"{a.output}/test.csv", index=False)
    print(f"scaler={a.scaler} train={train.shape} test={test.shape}")
    