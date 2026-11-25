"""GroupKFold with the scikit-learn <= 1.7 assignment rule, frozen so every teammate gets identical folds.

scikit-learn 1.8+ changed how GroupKFold assigns groups to folds, which moved the T2 judge from 0.6716 to 0.6552
on the same 81 contracts. tools/score_t2.py patches the judge to use this class.
Rule: groups sorted by size (largest first, stable), each assigned to the fold with the fewest samples so far.
"""
import numpy as np


class StableGroupKFold:
    def __init__(self, n_splits=5):
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        n_per_group = np.bincount(inv)
        order = np.argsort(n_per_group)[::-1]
        n_per_fold = np.zeros(self.n_splits)
        group_to_fold = np.zeros(len(uniq), dtype=int)
        for g in order:
            f = int(np.argmin(n_per_fold))
            n_per_fold[f] += n_per_group[g]
            group_to_fold[g] = f
        idx_fold = group_to_fold[inv]
        idx = np.arange(len(groups))
        for f in range(self.n_splits):
            yield idx[idx_fold != f], idx[idx_fold == f]
