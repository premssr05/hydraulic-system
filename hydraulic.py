"""Diagnose pump leakage and compare flow within rig configurations."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.pipeline import make_pipeline

URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
SHA = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
SENSORS = {"FS1": 600, "PS1": 6000, "VS1": 60}


def load(path=Path("data.zip")):
    if not path.exists():
        with urlopen(URL, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected UCI download")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Check data.zip against the original UCI archive")
    with ZipFile(path) as archive:
        profile = np.loadtxt(archive.open("profile.txt"), dtype=int)
        features = []
        for name, samples in SENSORS.items():
            raw = np.loadtxt(archive.open(name + ".txt"))
            if raw.shape != (2205, samples) or not np.isfinite(raw).all():
                raise ValueError(name)
            features.append(raw.mean(axis=1))
            if name == "FS1":
                phases = raw.reshape(len(raw), 12, 50).mean(axis=2)
    if profile.shape != (2205, 5):
        raise ValueError("Unexpected labels")
    _, groups = np.unique(profile[:, [0, 1, 3]], axis=0, return_inverse=True)
    return (
        np.column_stack(features + [phases]),
        profile[:, 2],
        groups,
        profile[:, 4] == 0,
    )


def bayesian_model():
    """Twelve categorical children sharing the leakage state as parent."""
    return make_pipeline(
        KBinsDiscretizer(
            n_bins=12, encode="ordinal", strategy="quantile", quantile_method="linear"
        ),
        CategoricalNB(alpha=1),
    )


def evaluate(x, y, groups):
    # Every cycle receives one prediction from a model that never saw its setup.
    predictions = {
        name: np.zeros((len(y), 3))
        for name in ("prior", "flow", "network", "phase_bn", "binned", "forest")
    }
    folds = np.zeros(len(y), dtype=int)
    for fold, (train, test) in enumerate(GroupKFold(5).split(x, y, groups)):
        assert not set(groups[train]).intersection(groups[test])
        folds[test] = fold
        predictions["prior"][test] = np.bincount(y[train]) / len(train)
        for name, features in (
            ("flow", x[:, :1]),
            ("network", x[:, :3]),
            ("phase_bn", x[:, 3:]),
        ):
            model = GaussianNB().fit(features[train], y[train])
            predictions[name][test] = model.predict_proba(features[test])
        binned = bayesian_model()
        binned.fit(x[train, 3:], y[train])
        predictions["binned"][test] = binned.predict_proba(x[test, 3:])
        forest = RandomForestClassifier(n_estimators=200, random_state=42)
        forest.fit(x[train, 3:], y[train])
        predictions["forest"][test] = forest.predict_proba(x[test, 3:])
    metrics = {}
    for name, p in predictions.items():
        labels = p.argmax(axis=1)
        metrics[name] = dict(
            accuracy=accuracy_score(y, labels),
            macro_f1=f1_score(y, labels, average="macro"),
            log_loss=log_loss(y, p),
            matrix=confusion_matrix(y, labels).tolist(),
        )
    return metrics, predictions, folds


def contrast(flow, y, groups):
    """Average paired differences, assigning equal weight to each complete setup."""
    differences = []
    for group in np.unique(groups):
        cells = [flow[(groups == group) & (y == level)] for level in (0, 2)]
        if all(len(cell) for cell in cells):
            differences.append(cells[0].mean() - cells[1].mean())
    if not differences:
        raise ValueError("No comparable settings")
    return dict(
        pairs=len(differences),
        mean=float(np.mean(differences)),
        minimum=float(min(differences)),
        maximum=float(max(differences)),
        pooled=float(flow[y == 0].mean() - flow[y == 2].mean()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", nargs=12, type=float, metavar="FLOW")
    args = parser.parse_args()
    x, y, groups, stable = load()
    if args.predict:
        model = bayesian_model().fit(x[:, 3:], y)
        print(
            dict(
                zip(
                    ("none", "weak", "severe"),
                    model.predict_proba([args.predict])[0].tolist(),
                )
            )
        )
        return
    report, posterior, folds = evaluate(x, y, groups)
    report["all"] = contrast(x[:, 0], y, groups)
    report["stable"] = contrast(x[stable, 0], y[stable], groups[stable])
    report["stable_cycles"] = int(stable.sum())
    report["means"] = [x[y == i, :3].mean(axis=0).tolist() for i in range(3)]
    result = json.dumps(report, indent=2)
    Path("results.json").write_text(result + "\n")
    print(result)
    np.savetxt(
        "cycles.csv",
        np.column_stack(
            [
                np.arange(1, len(y) + 1),
                groups,
                folds,
                y,
                x,
                posterior["network"],
                posterior["phase_bn"],
                posterior["binned"],
                posterior["forest"],
            ]
        ),
        delimiter=",",
        fmt="%.10g",
        comments="",
        header="cycle,group,fold,actual,FS1,PS1,VS1,"
        + ",".join(f"flow{i}" for i in range(12))
        + ",bn0,bn1,bn2,phase0,phase1,phase2,bin0,bin1,bin2,forest0,forest1,forest2",
    )


if __name__ == "__main__":
    main()
