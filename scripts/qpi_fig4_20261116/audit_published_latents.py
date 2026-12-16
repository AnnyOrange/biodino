#!/usr/bin/env python3
"""Audit explicitly published decision-tree paths on MorphoGenie Fig. 6 latents.

This is an audit, not a selection of the true Fig. 6b protocol. It never fits on
BioPanorama features and never tunes a tree to the published F1 values.
"""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


SOURCES = ("CCy", "LC", "CPA", "EMT")
TARGETS = ("CCy", "LC")
PATHS = (("test30_depth3", 0.3, 3), ("test20_depth7", 0.2, 7),
         ("test30_depth10_fig6a", 0.3, 10))
PUBLISHED = {
    ("CCy", "CCy"): 0.6347, ("LC", "CCy"): 0.6335,
    ("CPA", "CCy"): 0.6370, ("EMT", "CCy"): 0.6100,
    ("CCy", "LC"): 0.8253, ("LC", "LC"): 0.8128,
    ("CPA", "LC"): 0.8410, ("EMT", "LC"): 0.8230,
}


def read_csv(zf, name):
    with zf.open(name) as raw:
        return list(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(args.source_zip) as zf:
        for source in SOURCES:
            for target in TARGETS:
                prefix = f"SourceData/MainFigures/Fig6/Fig6a/Train{source}/Test{target}/"
                stem = f"Tr{source}_Tt{target}"
                xrows = read_csv(zf, prefix + f"Mix_Latent_{stem}.csv")
                yrows = read_csv(zf, prefix + f"Mix_Label_{stem}.csv")
                X = np.asarray([[float(v) for v in row[1:]] for row in xrows[1:]])
                y = np.asarray([row[1] for row in yrows[1:]])
                assert X.ndim == 2 and X.shape[1] == 10 and len(X) == len(y)
                for name, test_size, depth in PATHS:
                    # Published snippets omit the tree seed. Fix the global seed
                    # for repeatability; this does not prove Fig. 6b used it.
                    np.random.seed(1)
                    Xtr, Xte, ytr, yte = train_test_split(
                        X, y, test_size=test_size, random_state=1)
                    tree = DecisionTreeClassifier(criterion="gini", max_depth=depth)
                    tree.fit(Xtr, ytr)
                    pred = tree.predict(Xte)
                    row = dict(source=source, target=target, candidate=name,
                               n=len(y), n_test=len(yte), depth=depth,
                               test_size=test_size, published_f1=PUBLISHED[source, target],
                               accuracy=accuracy_score(yte, pred),
                               f1_macro=f1_score(yte, pred, average="macro"),
                               f1_weighted=f1_score(yte, pred, average="weighted"),
                               f1_micro=f1_score(yte, pred, average="micro"))
                    row["abs_diff_macro"] = abs(row["f1_macro"] - row["published_f1"])
                    records.append(row)
    with (args.out / "candidate_paths.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.out / "audit_metadata.json").write_text(json.dumps({
        "status": "PUBLISHED_CODE_PATH_AUDIT_NOT_OFFICIAL_REPRODUCTION",
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "source_zip": str(args.source_zip), "tree_random_state": None,
        "numpy_global_seed_before_each_fit": 1,
        "warning": "Candidate settings are from different code examples; no candidate is certified as Fig. 6b.",
    }, indent=2) + "\n")
    for name, _, _ in PATHS:
        subset = [r for r in records if r["candidate"] == name]
        print(name, "mean_abs_diff_macro", round(sum(r["abs_diff_macro"] for r in subset)/len(subset), 4),
              "max_abs_diff_macro", round(max(r["abs_diff_macro"] for r in subset), 4))


if __name__ == "__main__":
    main()
