"""Stage 2: absolute agreement, group-bootstrap intervals and LOWESS."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from statsmodels.nonparametric.smoothers_lowess import lowess

from eda_scores import load_scores, SCORE_COLUMNS, FIGURES_DIR, RESULTS_DIR
from targets import build_targets, TARGETS_PATH

SEED = 42
BOOTSTRAP_REPEATS = 2000
LOWESS_FRAC = 0.30
REFERENCE_BLOCK_SIZE = 32
METRICS = ("ICC(2,1)", "ICC(2,k)", "Krippendorff alpha (interval)")
KEYS = ["sequence_id", "source_record_group"]


def agreement_coefficients(scores):
    """Two-way absolute-agreement ICCs and interval alpha for complete ratings.

    Rows are units, columns are the same three raters. Negative estimates are
    retained; undefined coefficients are rejected instead of silently imputed.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("At least two complete three-rater rows are required.")
    n, k = x.shape
    grand = x.mean()
    row = x.mean(axis=1, keepdims=True)
    col = x.mean(axis=0, keepdims=True)
    ms_unit = k * np.square(row - grand).sum() / (n - 1)
    ms_rater = n * np.square(col - grand).sum() / (k - 1)
    ms_error = np.square(x - row - col + grand).sum() / ((n - 1) * (k - 1))
    numerator = ms_unit - ms_error
    denom_single = ms_unit + (k - 1) * ms_error + k * (ms_rater - ms_error) / n
    denom_average = ms_unit + (ms_rater - ms_error) / n
    # Interval alpha: expected squared distance is twice pooled sample variance.
    observed = 2 * np.square(x - row).sum() / (n * (k - 1))
    expected = 2 * x.var(ddof=1)
    if min(denom_single, denom_average, expected) <= 0:
        raise ValueError("Agreement is undefined for these ratings.")
    values = np.array([numerator / denom_single, numerator / denom_average,
                       1 - observed / expected])
    if not np.isfinite(values).all() or (values > 1 + 1e-10).any():
        raise ValueError("Invalid agreement coefficient.")
    return values


def blockwise_reference_alpha(scores, alpha_fn):
    """Exact interval alpha reference for complete, equally rated units.

    Recover each block's observed disagreement from the library alpha and
    its own expected disagreement. Combine by unit count, then use the
    full pooled expected disagreement. Never average block alpha values.
    Each library call has at most 32 units and 96 distinct rating values.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("At least two complete three-rater rows are required.")
    expected = 2 * x.var(ddof=1)
    if expected <= 0 or not np.isfinite(expected):
        raise ValueError("Interval alpha is undefined for constant ratings.")
    observed_sum = 0.0
    for start in range(0, len(x), REFERENCE_BLOCK_SIZE):
        block = x[start:start + REFERENCE_BLOCK_SIZE]
        local_expected = 2 * block.var(ddof=1)
        if local_expected == 0:
            # A block of identical values has exactly zero observed disagreement.
            continue
        local_alpha = alpha_fn(reliability_data=block.T,
                               level_of_measurement="interval")
        if not np.isfinite(local_alpha):
            raise ValueError("Reference library returned a non-finite alpha.")
        observed_sum += len(block) * (1 - local_alpha) * local_expected
    return 1 - (observed_sum / len(x)) / expected


def verify_reference_libraries(scores):
    """Cross-check point estimates with the project's pinned libraries."""
    import pingouin as pg
    import krippendorff

    wide = pd.DataFrame(scores, columns=SCORE_COLUMNS).rename_axis("unit").reset_index()
    long = wide.melt(id_vars="unit", var_name="rater", value_name="score")
    icc = pg.intraclass_corr(data=long, targets="unit", raters="rater",
                            ratings="score").set_index("Type")["ICC"]
    # Pingouin 0.5.5 labels; newer releases use explicit absolute agreement labels.
    labels = ("ICC2", "ICC2k") if "ICC2" in icc.index else ("ICC(A,1)", "ICC(A,k)")
    reference = [icc.loc[labels[0]], icc.loc[labels[1]],
                 blockwise_reference_alpha(scores, krippendorff.alpha)]
    np.testing.assert_allclose(agreement_coefficients(scores), reference,
                               atol=1e-10, rtol=1e-9)


def group_bootstrap(scores, groups, n_boot=BOOTSTRAP_REPEATS, seed=SEED):
    """Resample whole source groups with replacement, preserving multiplicity."""
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(scores) or pd.isna(groups).any():
        raise ValueError("Complete, aligned source group identifiers are required.")
    codes, unique = pd.factorize(groups, sort=True)
    if len(unique) < 2 or n_boot < 2:
        raise ValueError("At least two groups and two resamples are required.")
    agreement_coefficients(scores)
    order = np.argsort(codes, kind="stable")
    blocks = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(METRICS)))
    for i in range(n_boot):
        sampled = rng.integers(0, len(blocks), size=len(blocks))
        indices = np.concatenate([blocks[j] for j in sampled])
        # Duplicate groups remain duplicated, not deduplicated by sequence_id.
        draws[i] = agreement_coefficients(scores[indices])
    return draws


def summarize_agreement(targets, n_boot=BOOTSTRAP_REPEATS, seed=SEED, library_check=True):
    """Segment-weighted primary analysis and equally weighted group-mean sensitivity."""
    grouped = targets.groupby("source_record_group", sort=True)[SCORE_COLUMNS].mean().reset_index()
    rows = []
    for level, table in [("Segment Level", targets), ("Source Group Level", grouped)]:
        scores = table[SCORE_COLUMNS].to_numpy(dtype=float)
        groups = table["source_record_group"].to_numpy()
        print(f"{level}: calculating agreement for {len(scores)} units.", flush=True)
        point = agreement_coefficients(scores)
        if library_check:
            print("Cross-checking Pingouin and blockwise Krippendorff alpha...", flush=True)
            verify_reference_libraries(scores)
            print("Reference point estimates verified.", flush=True)
        print(f"Running {n_boot} source-group bootstrap draws...", flush=True)
        draws = group_bootstrap(scores, groups, n_boot, seed)
        print("Bootstrap completed.", flush=True)
        lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
        if not np.isfinite(draws).all() or (lower > upper).any():
            raise ValueError("Invalid bootstrap interval.")
        for metric, estimate, lo, hi in zip(METRICS, point, lower, upper):
            rows.append(dict(analysis_level=level, metric=metric, n_units=len(table),
                             n_source_groups=pd.Series(groups).nunique(), n_raters=3,
                             estimate=estimate, ci95_lower=lo, ci95_upper=hi,
                             bootstrap_repeats=n_boot, seed=seed,
                             ci_method="source-group percentile bootstrap",
                             reference_check="passed" if library_check else "not_run"))
    return pd.DataFrame(rows)


def build_lowess_curve(targets, frac=LOWESS_FRAC):
    """Non-robust local linear smooth of the original segment-level targets."""
    x = targets["doctoravg"].to_numpy(dtype=float)
    y = targets["D_SD"].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or len(np.unique(x)) < 3:
        raise ValueError("LOWESS needs finite data and varying mean scores.")
    if not 0 < frac <= 1:
        raise ValueError("LOWESS frac must be in (0, 1].")
    grid = np.linspace(x.min(), x.max(), 200)
    fitted = lowess(y, x, frac=frac, it=0, delta=0, xvals=grid, missing="none")
    if fitted.shape != grid.shape or not np.isfinite(fitted).all():
        raise ValueError("LOWESS returned invalid predictions.")
    return pd.DataFrame({"doctoravg": grid, "lowess_D_SD": fitted})


def save_checked_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path, float_precision="round_trip"),
                                  table.reset_index(drop=True), check_dtype=False,
                                  check_exact=False, atol=1e-10, rtol=0)
    print(f"Saved and verified: {path}")


def save_lowess_plot(targets, curve, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(targets["doctoravg"], targets["D_SD"], s=12, alpha=0.22,
               color="steelblue", edgecolors="none", label="CTG segments")
    ax.plot(curve["doctoravg"], curve["lowess_D_SD"], color="darkorange", lw=2.6,
            label=f"LOWESS (frac={LOWESS_FRAC}, it=0)")
    ax.set(title="Expert disagreement by mean expert score",
           xlabel="Mean expert score (doctoravg)", ylabel="Disagreement (D_SD)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    ax.text(0.02, 0.98, f"n = {len(targets):,} segments", transform=ax.transAxes,
            va="top", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    with Image.open(path) as image:
        if image.format != "PNG" or min(image.size) < 1000:
            raise ValueError("Unexpected PNG output.")
        image.verify()
    print(f"Saved and verified: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-library-check", action="store_true",
                        help="Development only; do not use for final project results.")
    args = parser.parse_args()
    targets = build_targets(load_scores()).sort_values("sequence_id").reset_index(drop=True)
    if len(targets) != 3701 or targets[KEYS[1]].nunique() != 1357:
        raise ValueError("Unexpected CTG dataset version.")
    previous = pd.read_csv(TARGETS_PATH, float_precision="round_trip").sort_values("sequence_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(previous, targets, check_dtype=False,
                                  check_exact=False, atol=1e-10, rtol=0)
    print("Stage 3 target consistency: 3701 rows verified.")
    summary = summarize_agreement(targets, library_check=not args.skip_library_check)
    curve = build_lowess_curve(targets)
    print("\n--- AGREEMENT AND 95% GROUP BOOTSTRAP INTERVALS ---")
    print(summary.round(6).to_string(index=False))
    print("\n--- LOWESS SUMMARY ---")
    peak = curve.loc[curve["lowess_D_SD"].idxmax()]
    print(f"frac={LOWESS_FRAC}, it=0, grid points={len(curve)}")
    print(f"Curve start={curve.iloc[0]['lowess_D_SD']:.6f}; "
          f"peak={peak['lowess_D_SD']:.6f} at doctoravg={peak['doctoravg']:.6f}; "
          f"end={curve.iloc[-1]['lowess_D_SD']:.6f}")
    save_checked_csv(summary, RESULTS_DIR / "reliability_results.csv")
    save_checked_csv(curve, RESULTS_DIR / "doctoravg_d_sd_lowess.csv")
    save_lowess_plot(targets, curve, FIGURES_DIR / "doctoravg_d_sd_lowess.png")
    if args.skip_library_check:
        print("Development run only: library cross-check NOT performed.")
    else:
        print("Pingouin and Krippendorff point estimates verified at both levels.")
    print("Stage 2 reliability and LOWESS analysis completed successfully.")


if __name__ == "__main__":
    main()
