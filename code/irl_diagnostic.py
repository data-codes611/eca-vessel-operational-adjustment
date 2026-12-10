"""Identifiable reduced one-step maximum-entropy diagnostic, with assumed action support.

This is an action-distribution model. It is not a fitted multi-step vessel IRL model.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def probabilities(features, weights):
    reward = features @ weights
    unnormalised = np.exp(reward - reward.max())
    return unnormalised / unnormalised.sum()


def objective(features, weights, target):
    reward = features @ weights
    maximum = reward.max()
    return maximum + np.log(np.exp(reward - maximum).sum()) - target @ weights


def fit(features, target):
    weights = np.zeros(features.shape[1])
    for iteration in range(100):
        policy = probabilities(features, weights)
        mean = policy @ features
        gradient = mean - target
        if np.max(np.abs(gradient)) < 1e-8:
            return weights
        centered = features - mean
        hessian = centered.T @ (policy[:, None] * centered)
        step = np.linalg.solve(hessian + 1e-10 * np.eye(len(weights)), gradient)
        rate = 1.0
        loss = objective(features, weights, target)
        while rate > 1e-8 and objective(features, weights - rate * step, target) > loss:
            rate /= 2
        weights -= rate * step
    raise RuntimeError("Maximum-entropy moment matching failed to converge")


def main():
    actions = np.arange(3, 30.01, .5)
    features = np.column_stack([1 / actions, actions**2])
    features = (features - features.mean(axis=0)) / features.std(axis=0)
    truth = np.array([-.7, -.5])
    recovered = fit(features, probabilities(features, truth) @ features)
    assert np.allclose(recovered, truth, atol=1e-6)
    folder = ROOT / "results/operational"
    data = pd.read_parquet(folder / "event_panel.parquet")
    estimates = pd.read_csv(folder / "event_estimates.csv")
    selected = estimates.loc[(estimates.cutoff_nm == 0) & (estimates.bandwidth_nm == 2) & (estimates.donut_nm == .05)]
    sample = data.loc[data.event.isin(selected.event) & data.distance_nm.abs().between(.05, 2)
                      & data.sog.between(3, 30)].copy()
    sample = sample.drop_duplicates(["region", "mmsi", "base_date_time", "longitude", "latitude"])
    sample["inside"] = sample.distance_nm > 0
    sample["action"] = np.rint((sample.sog - 3) / .5).astype(int)
    held_out = {mmsi: int.from_bytes(hashlib.sha256(str(int(mmsi)).encode()).digest()[:8], "big") % 5 == 0
                for mmsi in sample.mmsi.unique()}
    sample["split"] = np.where(sample.mmsi.map(held_out), "test", "train")
    assert set(sample.loc[sample.split == "test", "mmsi"]).isdisjoint(sample.loc[sample.split == "train", "mmsi"])
    records = []
    fitted = {}
    for side in [False, True]:
        for split in ["train", "test"]:
            subset = sample.loc[(sample.inside == side) & (sample.split == split)]
            observation_weights = 1 / subset.groupby("mmsi").action.transform("size").to_numpy()
            histogram = np.bincount(subset.action, weights=observation_weights, minlength=len(actions))
            histogram /= histogram.sum()
            fitted[(side, split)] = histogram
            records.append(dict(side="inside" if side else "outside", split=split, points=len(subset), ships=subset.mmsi.nunique()))
    stable_weights = fit(features, .5 * (fitted[(False, "train")] + fitted[(True, "train")]) @ features)
    changing_weights = {side: fit(features, fitted[(side, "train")] @ features) for side in [False, True]}
    stable_policy = probabilities(features, stable_weights)
    changing_policies = {side: probabilities(features, changing_weights[side]) for side in [False, True]}
    scores = []
    for side in [False, True]:
        test = fitted[(side, "test")]
        scores.append(dict(side="inside" if side else "outside",
                           stable_test_cross_entropy=float(-test @ np.log(stable_policy)),
                           area_specific_test_cross_entropy=float(-test @ np.log(changing_policies[side])),
                           uniform_test_cross_entropy=float(np.log(len(actions)))))
    test_rows = sample.loc[sample.split == "test"].copy()
    test_rows["predictive_gain"] = 0.0
    for side in [False, True]:
        mask = test_rows.inside == side
        actions_seen = test_rows.loc[mask, "action"].to_numpy()
        test_rows.loc[mask, "predictive_gain"] = np.log(changing_policies[side][actions_seen]) - np.log(stable_policy[actions_seen])
    gains = test_rows.groupby(["mmsi", "inside"]).predictive_gain.mean().groupby("mmsi").mean().to_numpy()
    generator = np.random.default_rng(20261125)
    interval = np.quantile(generator.choice(gains, size=(2000, len(gains))).mean(axis=1), [.025, .975])
    result = dict(model="reduced_one_step_maximum_entropy_action_distribution", empirical_preference_identification=False,
                  action_grid_knots=[3, 30, .5], features=["normalised inverse SOG", "normalised squared SOG"],
                  split_rule="first eight SHA256 bytes of canonical MMSI modulo 5 equals zero held out", weighting="equal vessels within each side, equal sides",
                  stable_weights=stable_weights.tolist(),
                  outside_weights=changing_weights[False].tolist(), inside_weights=changing_weights[True].tolist(),
                  sample=records, held_out_scores=scores,
                  held_out_vessels=len(gains), mean_predictive_gain_nats=float(gains.mean()),
                  predictive_gain_vessel_bootstrap_95_interval=interval.tolist(),
                  interpretation="Coefficients depend on the assumed speed choice set, proxy features and fixed temperature. Costs, emissions and multi-step planning remain unobserved.")
    (folder / "reduced_maxent_diagnostic.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(dict(speed_knots=actions, stable=stable_policy, outside=changing_policies[False],
                      inside=changing_policies[True])).to_csv(folder / "reduced_maxent_policies.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
