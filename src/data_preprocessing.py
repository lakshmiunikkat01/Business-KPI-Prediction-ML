import pandas as pd

def load_data(path):
    # FIX: specify encoding for Kaggle Superstore dataset
    return pd.read_csv(path, encoding="latin1")

def handle_missing_values(df):
    return df.fillna(df.median(numeric_only=True))

def remove_outliers(df):
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1

    df = df[~((df < (Q1 - 1.5 * IQR)) |
              (df > (Q3 + 1.5 * IQR))).any(axis=1)]
    return df

def preprocess_data():
   
    df = load_data("data/raw/business_data.csv")


    df = df.select_dtypes(include=["int64", "float64"])

    # Handle missing values
    df = handle_missing_values(df)

   
    df = remove_outliers(df)

    # Save processed data
    df.to_csv("data/processed/cleaned_data.csv", index=False)
    print(" Cleaned data saved to data/processed/cleaned_data.csv")

if __name__ == "__main__":
    preprocess_data()
