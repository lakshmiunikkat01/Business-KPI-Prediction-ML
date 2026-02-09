import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import numpy as np


df = pd.read_csv("data/processed/cleaned_data.csv")

TARGET = "Profit"

X = df.drop(TARGET, axis=1)
y = df[TARGET]


with open("models/best_model.pkl", "rb") as f:
    model = pickle.load(f)


preds = model.predict(X.values)


rmse = mean_squared_error(y, preds) ** 0.5
print("Final Model RMSE:", rmse)


errors = y - preds
sns.histplot(errors, kde=True)
plt.title("Prediction Error Distribution")
plt.tight_layout()
plt.savefig("outputs/error_distribution.png")
plt.close()

print(" Evaluation completed. Plot saved in outputs/error_distribution.png")
