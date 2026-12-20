"""Single-feature leakage audit on Train rows.

For every numeric column three shallow trees are fitted on that column alone:

* attack    - average precision for BENIGN vs attack (how strong a shortcut is);
* day       - balanced accuracy for the capture day inside BENIGN (burst leakage);
* host      - balanced accuracy for the internal source host inside BENIGN.

A column that names the host without any attack being present carries identity,
so a model could learn "the attacker's machine" instead of "the attack".
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier

TREE = {"max_leaf_nodes": 16, "min_samples_leaf": 50, "random_state": 0}
SAMPLE = 400_000


def single_feature_audit(
    x: np.ndarray, names: list[str], meta: pd.DataFrame, rows: np.ndarray
) -> pd.DataFrame:
    """Score each column of ``x`` on a fixed random sample of ``rows``."""
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(rows, min(SAMPLE, len(rows)), replace=False))
    part = meta.iloc[sample]
    attack = (part["Label"] != "BENIGN").to_numpy()
    day, host = part["day"].to_numpy(), part["Source IP"].to_numpy()
    top_hosts = part.loc[
        ~attack & part["Source IP"].str.startswith("192.168.10."), "Source IP"
    ].value_counts()
    internal = np.isin(host, top_hosts.index[:12])
    fit = rng.random(len(sample)) < 0.5
    values = np.array(x[sample])

    def balanced(column: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
        tree = DecisionTreeClassifier(class_weight="balanced", **TREE)
        tree.fit(column[fit & mask], target[fit & mask])
        return balanced_accuracy_score(target[~fit & mask], tree.predict(column[~fit & mask]))

    def audit(index: int) -> dict:
        column = values[:, [index]]
        tree = DecisionTreeClassifier(**TREE).fit(column[fit], attack[fit])
        return {
            "feature": names[index],
            "attack AP": average_precision_score(attack[~fit], tree.predict_proba(column[~fit])[:, 1]),
            "day (benign only)": balanced(column, day, ~attack),
            "host (benign only)": balanced(column, host, ~attack & internal),
        }

    table = pd.DataFrame(Parallel(4, prefer="threads")(delayed(audit)(i) for i in range(len(names))))
    table.attrs["chance"] = {"attack AP": attack.mean(), "day": 0.2, "host": 1 / 12}
    return table.sort_values("host (benign only)", ascending=False, ignore_index=True)
