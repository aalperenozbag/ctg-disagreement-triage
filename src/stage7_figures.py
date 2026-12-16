"""Outer-test reliability and TreeSHAP plots for a single rotation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss

from .stage7_xgb import FOLD


def finish(fig, path):
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def calibration(p, path, label):
    if set(p.model) != {"Logistic"} or not p.probability.between(0, 1).all():
        raise ValueError("Use validated held-out Logistic probabilities")
    bins = pd.cut(p.probability, np.linspace(0, 1, 11), include_lowest=True, labels=False)
    curve = p.groupby(bins.rename("bin"), observed=True).agg(
        n=("D_high", "size"), predicted=("probability", "mean"), observed=("D_high", "mean"))
    curve.to_csv(path / "reliability.csv")
    records = [dict(repeat=r, outer_fold=f, brier=brier_score_loss(g.D_high, g.probability))
               for (r, f), g in p.groupby(FOLD)]
    pd.DataFrame(records).to_csv(path / "brier.csv", index=False)
    brier = brier_score_loss(p.D_high, p.probability)
    fig, ax = plt.subplots(figsize=(5.5, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#98a3af")
    ax.plot(curve.predicted, curve.observed, "o-", color="#006b73", lw=2)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel="Mean predicted probability",
           ylabel="Observed high-disagreement fraction",
           title=f"{label}   |   Held-out calibration\nPooled Brier score {brier:.4f}")
    finish(fig, path / "calibration.png")
    return brier


def explain(p, X, models, path, label):
    """Explain each row only with the corresponding outer training fit."""
    values, inputs = [], []
    for (r, f), part in p.groupby(FOLD):
        test = X.loc[part.sequence_id]
        model = xgb.Booster()
        model.load_model(models / f"r{r}-f{f}.ubj")
        model.set_param({"nthread": 2})
        matrix = xgb.DMatrix(test, nthread=2)
        contrib = model.predict(matrix, pred_contribs=True)
        np.testing.assert_allclose(model.predict(matrix), part.y_pred, atol=1e-5)
        np.testing.assert_allclose(contrib.sum(axis=1), part.y_pred, atol=1e-4, rtol=1e-5)
        values.append(contrib[:, :-1])
        inputs.append(test)
    shap = pd.DataFrame(np.vstack(values), columns=X.columns)
    features = pd.concat(inputs, ignore_index=True)
    importance = shap.abs().mean().sort_values(ascending=False)
    importance.rename("mean_absolute_shap").to_csv(path / "shap.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    top = importance.head(15).iloc[::-1]
    ax.barh(top.index, top, color="#00777a")
    ax.set(xlabel="Mean absolute SHAP value (disagreement units)",
           title=f"{label}   |   XGBoost contributions on held-out segments")
    ax.spines[["top", "right"]].set_visible(False)
    finish(fig, path / "figure4.png")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained", sharey=True)
    for ax, col in zip(axes, importance.index[:3]):
        ax.axhline(0, color="#99adba", lw=.8)
        ax.scatter(features[col], shap[col], s=4, color="#006b73", alpha=.15, edgecolors="none")
        ax.set_xlabel(col)
    axes[0].set_ylabel("SHAP value")
    fig.suptitle(f"{label}   |   Top three features, observed values only")
    finish(fig, path / "dependence.png")
