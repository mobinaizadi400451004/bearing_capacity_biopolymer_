"""Compare PSO-ANN and gradient boosting for soil bearing capacity."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyswarms as ps
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "q_ult_kpa"
DROP_COLS = [
    "record_id", "study_id", "soil_type", "uscs_class", "biopolymer_type",
    "biopolymer_family", "mixing_method", "ucs_kpa", "q_allow_kpa",
    "bearing_capacity_index_bci",
]


def main():
    candidates = [
        os.path.join("data", "biopolymer_bearing_capacity_1000.csv"),
        os.path.join("data", "bearing_capacity_biopolymer_1000.csv"),
        "biopolymer_bearing_capacity_1000.csv",
        "bearing_capacity_biopolymer_1000.csv",
    ]
    filename = next((candidate for candidate in candidates if os.path.exists(candidate)), None)
    if filename is None:
        raise FileNotFoundError(f"No dataset found among: {candidates}")
    df = pd.read_csv(filename).rename(columns={"BearingCapacity": TARGET, "UCS": "ucs_kpa"})
    print(f"Loaded {filename}: {df.shape}")

    features = df.drop(columns=DROP_COLS + [TARGET], errors="ignore").select_dtypes(include=[np.number])
    features = features.dropna(axis=1, how="all")
    feature_cols = list(features.columns)
    x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(
        features, df[TARGET], test_size=0.2, random_state=42
    )
    imputer = SimpleImputer(strategy="mean")
    x_train_imputed = pd.DataFrame(imputer.fit_transform(x_train_raw), columns=feature_cols, index=x_train_raw.index)
    x_test_imputed = pd.DataFrame(imputer.transform(x_test_raw), columns=feature_cols, index=x_test_raw.index)
    feature_scaler = StandardScaler()
    x_train = feature_scaler.fit_transform(x_train_imputed)
    x_test = feature_scaler.transform(x_test_imputed)
    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(y_train_raw.to_numpy().reshape(-1, 1))
    y_test = target_scaler.transform(y_test_raw.to_numpy().reshape(-1, 1))
    input_dim = x_train.shape[1]
    hidden1, hidden2 = 16, 8
    w1_end = input_dim * hidden1
    b1_end = w1_end + hidden1
    w2_end = b1_end + hidden1 * hidden2
    b2_end = w2_end + hidden2
    w3_end = b2_end + hidden2

    def predict(values, weights):
        w1 = weights[:w1_end].reshape(input_dim, hidden1)
        b1 = weights[w1_end:b1_end].reshape(hidden1)
        w2 = weights[b1_end:w2_end].reshape(hidden1, hidden2)
        b2 = weights[w2_end:b2_end].reshape(hidden2)
        w3 = weights[b2_end:w3_end].reshape(hidden2, 1)
        b3 = weights[w3_end:w3_end + 1].reshape(1)
        return np.tanh(np.tanh(values @ w1 + b1) @ w2 + b2) @ w3 + b3

    def mse_cost(weights):
        return np.array([np.mean((predict(x_train, weight) - y_train) ** 2) for weight in weights])

    np.random.seed(42)
    optimizer = ps.single.GlobalBestPSO(
        n_particles=50, dimensions=w3_end + 1,
        options={"c1": 1.494, "c2": 1.494, "w": 0.729},
    )
    _, best_position = optimizer.optimize(mse_cost, iters=250)
    pso_prediction = target_scaler.inverse_transform(predict(x_test, best_position))
    pso_actual = target_scaler.inverse_transform(y_test)
    pso_metrics = metrics(pso_actual, pso_prediction)

    x_train, x_test, y_train, y_test = x_train_imputed, x_test_imputed, y_train_raw, y_test_raw
    model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    gbr_metrics = metrics(y_test, prediction)
    print(f"PSO-ANN: R2={pso_metrics[0]:.4f} | MAE={pso_metrics[1]:.2f} | RMSE={pso_metrics[2]:.2f}")
    print(f"GBR: R2={gbr_metrics[0]:.4f} | MAE={gbr_metrics[1]:.4f} | RMSE={gbr_metrics[2]:.4f}")

    plt.figure(figsize=(10, 6))
    sns.histplot(y_test - prediction, bins=30, kde=True, color="goldenrod", edgecolor="black")
    plt.axvline(0, color="red", linestyle="--", lw=2)
    plt.title("Residual Error Distribution - Gradient Boosting")
    plt.xlabel("Residual (kPa)")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.3)
    save_plot("gbr_residual_histogram.png")

    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, prediction, alpha=0.7, color="darkgreen", edgecolor="black")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    plt.xlabel("Actual q_ult (kPa)")
    plt.ylabel("Predicted q_ult (kPa)")
    plt.title("Actual vs Predicted - Gradient Boosting")
    plt.grid(alpha=0.3)
    save_plot("gbr_actual_vs_predicted.png")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    bars = ax1.bar(["PSO-ANN", "GBR"], [pso_metrics[0], gbr_metrics[0]], color=["#A5C9CA", "#395B64"], alpha=0.85, width=0.55)
    ax1.set_xlabel("Model")
    ax1.set_ylabel("R2 Score", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(min(0, pso_metrics[0], gbr_metrics[0]) - 0.1, max(1.1, pso_metrics[0] + 0.1, gbr_metrics[0] + 0.1))
    for bar in bars:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.3f}", ha="center", va="bottom", fontweight="bold")
    ax2 = ax1.twinx()
    ax2.plot(["PSO-ANN", "GBR"], [pso_metrics[1], gbr_metrics[1]], color="tab:red", marker="o", markersize=9, lw=2.5, ls="--")
    ax2.set_ylabel("MAE (kPa)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(0, max(pso_metrics[1], gbr_metrics[1]) * 1.15)
    plt.title("PSO-ANN vs Gradient Boosting")
    save_plot("model_comparison_summary.png")

    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    top_n = min(15, len(importance))
    plt.figure(figsize=(10, 7))
    sns.barplot(x=importance.iloc[:top_n].values, y=importance.iloc[:top_n].index, palette="viridis")
    plt.title(f"Top {top_n} Feature Importances - Gradient Boosting")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    save_plot("gbr_feature_importance.png")
    print(importance.head(15))
    importance.to_csv("gbr_feature_importance.csv", header=["importance"])

    base = x_train.mean(numeric_only=True).to_dict()
    for column, color, filename, xlabel in [
        ("biopolymer_dosage_pct", "darkred", "sensitivity_biopolymer_dosage.png", "Dosage (%)"),
        ("curing_time_days", "navy", "sensitivity_curing_time.png", "Curing time (days)"),
    ]:
        if column not in feature_cols:
            print(f"[skip] {column} not found in features")
            continue
        values = np.linspace(x_train[column].min(), x_train[column].max(), 60)
        samples = pd.DataFrame([dict(base, **{column: value}) for value in values]).reindex(columns=feature_cols)
        plt.figure(figsize=(10, 6))
        plt.plot(values, model.predict(samples), color=color, lw=3)
        plt.title(f"Sensitivity: {column}")
        plt.xlabel(xlabel)
        plt.ylabel("Predicted q_ult (kPa)")
        plt.grid(alpha=0.3)
        save_plot(filename)


def metrics(actual, predicted):
    return (r2_score(actual, predicted), mean_absolute_error(actual, predicted),
            np.sqrt(mean_squared_error(actual, predicted)))


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
