import mlflow
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

data = np.load("data/drift_reference.npz")

reference = data["reference"]
test = data["test"]


def calculate_psi(expected, actual):

    bins = np.linspace(0, 1, 11)

    exp = np.histogram(expected, bins=bins)[0]
    act = np.histogram(actual, bins=bins)[0]

    exp = np.maximum(exp / exp.sum(), 0.000001)
    act = np.maximum(act / act.sum(), 0.000001)

    return np.sum((act - exp) * np.log(act / exp))


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fashion Drift Monitoring")

results = []

for seed in range(42, 47):

    rng = np.random.default_rng(seed)

    sample = test[rng.choice(len(test), 2000, replace=False)]

    for change in [0, 0.1, 0.2, 0.3]:

        shifted = np.clip(sample + change, 0, 1)
        current = shifted.mean(axis=1)

        psi = calculate_psi(reference, current)
        ks = ks_2samp(reference, current)

        with mlflow.start_run():

            mlflow.log_param("seed", seed)
            mlflow.log_param("brightness_shift", change)

            mlflow.log_metric("PSI", psi)
            mlflow.log_metric("KS", ks.statistic)
            mlflow.log_metric("KS_pvalue", ks.pvalue)

            mlflow.log_artifact("models/classifier.pkl")
            mlflow.log_artifact("models/pca.pkl")

        results.append({
            "Seed": seed,
            "Shift": change,
            "PSI": psi,
            "KS": ks.statistic,
            "P-value": ks.pvalue
        })

df = pd.DataFrame(results)

print(df.groupby("Shift")[["PSI", "KS"]].agg(["mean", "std"]))

df.to_csv("results/drift.csv", index=False)