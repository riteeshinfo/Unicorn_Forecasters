"""US17Preprocessor: the shared preprocessing step for every US20 to US24 model.

Copied from notebook 06B-125 (cells "3. Decisions" and "4. The pipeline"), so the class and its constants are the
team's own. Two small changes were needed to use it outside the notebook, and nothing else was touched:
  1. The notebook builds TRAIN_IDS from its `panel` table. Here it is read from train_ids.csv (the same 6,105
     training companies, fixed by the US20 protocol) the first time it is needed.
  2. A --check command at the bottom compares a fresh fit with the saved fitted preprocessors.

fit() needs the "id" column next to the traits (it checks that every fitting row is a training company).

    python us17_preprocess.py --check --features features_core.csv --us20-dir .
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TRAITS = ["hub_density", "is_hub", "is_usa", "location_known", "sector", "sector_known",
          "first_round_amt_log", "first_round_disclosed", "follow_on_rounds_12m", "follow_on_raised_12m_log",
          "has_pre_a_seed", "early_investor_breadth", "early_investors_disclosed",
          "founder_prior_exit_asof", "founder_history_known",
          "age_at_first_funding_yrs", "founded_known", "first_round_quarter"]
EXPECTED_FINGERPRINT = "cb53e7d075c8f5c96bf85079f746a43d6e7ae6ea5fda4ebfdd4f0dc7598bdbec"   # the Sprint 2 US17 table

EXCLUSIONS = {
    "first_round_quarter": {"status": "PROPOSED - awaiting team approval",
                            "reason": "t0 dates heap on 1 January (year-only dates); Q1 inflated; heaping differs train vs test (06B-124)"},
    "sector_known": {"status": "PROPOSED - awaiting team approval",
                     "reason": "identical to sector == '__missing__', already a sector level (06B-124)"},
}
INPUT_TRAITS = [c for c in TRAITS if c not in EXCLUSIONS]
CATEGORICAL = [c for c in ("sector", "first_round_quarter") if c in INPUT_TRAITS]
RARE_LEVEL, MISSING_LEVEL = "__rare__", "__missing__"
# known flag -> traits whose missing values it marks (every NaN must have flag = 0)
MISSING_FLAGS = {"location_known": ["hub_density", "is_hub", "is_usa"],
                 "first_round_disclosed": ["first_round_amt_log"],
                 "early_investors_disclosed": ["early_investor_breadth"],
                 "founder_history_known": ["founder_prior_exit_asof"],
                 "founded_known": ["age_at_first_funding_yrs"],
                 "follow_on_raised_12m_known": ["follow_on_raised_12m_log"]}
DERIVED_FLAGS = {"follow_on_raised_12m_known": "follow_on_raised_12m_log"}   # the one trait with NaN and no flag
CAP_LOW = {"first_round_amt_log": 0.01}
CAP_HIGH = {"first_round_amt_log": 0.99, "follow_on_rounds_12m": 0.99, "follow_on_raised_12m_log": 0.99,
            "early_investor_breadth": 0.99, "age_at_first_funding_yrs": 0.99}
BINARY_TRAITS = {"is_hub", "is_usa", "has_pre_a_seed", "founder_prior_exit_asof"}
PROHIBITED = {"status", "was_acquired", "went_public", "acquisition_count", "exit_date", "closed_at",
              "days_cutoff_to_exit", "term_code", "price_amount", "acquired_at", "public_at", "funding_rounds",
              "funding_total_usd", "funding_round_count", "total_raised_usd", "last_funding_at", "last_funding_date",
              "has_venture_round", "had_series_a", "had_series_b", "had_series_c_plus", "had_private_equity",
              "had_angel_seed_round", "had_crowdfunding", "had_other_round", "had_venture_round_v2",
              "investment_count_received", "distinct_investor_count", "milestones", "milestone_count",
              "first_milestone_at", "last_milestone_at", "relationships", "person_count", "office_count",
              "has_multiple_offices", "updated_at", "investment_rounds", "invested_companies",
              "founder_prior_exit_count", "founder_prior_company_count", "founder_has_prior_exit",
              "is_last_round", "participants"}
NON_INPUT_COLUMNS = {"id", "split", "t0", "as_of", "t0_year", "label", "label_h2"}

def _find_train_ids_file(explicit=None):
    cands = [explicit, os.environ.get("US17_TRAIN_IDS")]
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        for rel in ("train_ids.csv", "123-125/train_ids.csv", "US20_outputs/123-125/train_ids.csv"):
            cands.append(base / rel)
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError("train_ids.csv not found. Put it in the working folder or set US17_TRAIN_IDS to its path.")


class _LazyTrainIds:
    """Behaves like the set TRAIN_IDS of the notebook, read from train_ids.csv on first use."""
    _ids = None

    def _load(self):
        if self._ids is None:
            self._ids = set(pd.read_csv(_find_train_ids_file(), dtype=str).iloc[:, 0])
        return self._ids

    def __rsub__(self, other):
        return set(other) - self._load()

    def __iter__(self):
        return iter(self._load())

    def __len__(self):
        return len(self._load())


TRAIN_IDS = _LazyTrainIds()



class US17Preprocessor(BaseEstimator, TransformerMixin):
    """Shared preprocessing for every US20-US24 model. kind = "linear" (logistic regression) or "tree"."""

    def __init__(self, kind="tree", check_train_ids=True):
        self.kind = kind
        self.check_train_ids = check_train_ids

    # ---- guards ----
    @staticmethod
    def _guard(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("expects a DataFrame with the US17 columns")
        bad = (set(X.columns) & PROHIBITED) - NON_INPUT_COLUMNS
        if bad:
            raise ValueError(f"prohibited / outcome-side column(s) in the input: {sorted(bad)}")
        unknown = set(X.columns) - set(TRAITS) - NON_INPUT_COLUMNS
        if unknown:
            raise ValueError(f"column(s) not in the US17 table: {sorted(unknown)} - review them for leakage first")
        missing = set(INPUT_TRAITS) - set(X.columns)
        if missing:
            raise ValueError(f"missing US17 trait(s): {sorted(missing)}")

    @staticmethod
    def _base(X):
        D = X[INPUT_TRAITS].copy()
        for flag, trait in DERIVED_FLAGS.items():
            D[flag] = D[trait].notna().astype(int)
        for flag, traits in MISSING_FLAGS.items():
            for t in traits:
                if t in D and flag in D:
                    n = int((D[t].isna() & (D[flag] != 0)).sum())
                    if n:
                        raise ValueError(f"{n} missing value(s) in {t} without {flag} = 0")
        return D

    # ---- fit: training rows only ----
    def fit(self, X, y=None):
        if self.kind not in ("linear", "tree"):
            raise ValueError("kind must be 'linear' or 'tree'")
        self._guard(X)
        if "split" in X and not (X["split"] == "train").all():
            raise ValueError("fit() received non-training rows")
        if self.check_train_ids:
            outside = set(X["id"]) - TRAIN_IDS
            if outside:
                raise ValueError(f"fit() received {len(outside)} companies outside the training years")
        D = self._base(X)
        self.levels_ = {c: sorted(set(D[c].fillna(MISSING_LEVEL).astype(str)) | {RARE_LEVEL}) for c in CATEGORICAL}
        self.numeric_ = [c for c in D.columns if c not in CATEGORICAL]
        self.lo_, self.hi_, self.fill_, self.mean_, self.sd_, self.continuous_ = {}, {}, {}, {}, {}, []
        if self.kind == "linear":
            self.lo_ = {c: float(D[c].quantile(q)) for c, q in CAP_LOW.items() if c in D}
            self.hi_ = {c: float(D[c].quantile(q)) for c, q in CAP_HIGH.items() if c in D}
            capped = self._cap(D)
            self.fill_ = {c: float(capped[c].median()) for c in self.numeric_ if capped[c].isna().any()}
            filled = capped.fillna(self.fill_)
            self.continuous_ = [c for c in self.numeric_ if c not in BINARY_TRAITS and c not in MISSING_FLAGS]
            self.mean_ = {c: float(filled[c].mean()) for c in self.continuous_}
            self.sd_ = {c: float(filled[c].std(ddof=0)) or 1.0 for c in self.continuous_}
        self.n_fit_rows_ = len(D)
        self.feature_names_out_ = self.numeric_ + [f"{c}={v}" for c in CATEGORICAL for v in self.levels_[c]]
        return self

    def _cap(self, D):
        D = D.copy()
        for c, v in self.lo_.items():
            D[c] = D[c].clip(lower=v)
        for c, v in self.hi_.items():
            D[c] = D[c].clip(upper=v)
        return D

    # ---- transform ----
    def transform(self, X):
        self._guard(X)
        D = self._base(X)
        self.unseen_levels_ = {}
        for c in CATEGORICAL:
            v = D[c].fillna(MISSING_LEVEL).astype(str)
            unseen = ~v.isin(self.levels_[c])
            self.unseen_levels_[c] = int(unseen.sum())           # unseen level -> "__rare__" (Sprint 2 rule)
            D[c] = v.where(~unseen, RARE_LEVEL)
        if self.kind == "linear":
            D = self._cap(D)
            D[self.numeric_] = D[self.numeric_].fillna(self.fill_)
            for c in self.continuous_:
                D[c] = (D[c] - self.mean_[c]) / self.sd_[c]
        out = pd.concat([D[self.numeric_].astype(float)] +
                        [pd.DataFrame({f"{c}={v}": (D[c] == v).astype(float) for v in self.levels_[c]}, index=D.index)
                         for c in CATEGORICAL], axis=1)[self.feature_names_out_]
        if self.kind == "linear" and out.isna().any().any():
            raise ValueError("linear output contains NaN")
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)

    def params_report(self):
        return {"kind": self.kind, "n_fit_rows": self.n_fit_rows_, "us17_table_fingerprint": EXPECTED_FINGERPRINT,
                "input_traits": INPUT_TRAITS, "excluded_traits": EXCLUSIONS, "derived_flags": DERIVED_FLAGS,
                "output_columns": self.feature_names_out_, "categorical_levels": self.levels_,
                "caps_low": self.lo_, "caps_high": self.hi_, "fill_values_median": self.fill_,
                "standardised": {c: {"mean": self.mean_[c], "sd": self.sd_[c]} for c in self.continuous_}}


# ----------------------------------------------------------------------------------------------------------
# Check against the saved fitted preprocessors
# ----------------------------------------------------------------------------------------------------------
class _Saved:
    def __setstate__(self, st):
        self.__dict__.update(st)


def _load_saved(path):
    import __main__
    import joblib
    had = getattr(__main__, "US17Preprocessor", None)
    __main__.US17Preprocessor = _Saved
    try:
        return joblib.load(path).__dict__
    finally:
        if had is None:
            del __main__.US17Preprocessor
        else:
            __main__.US17Preprocessor = had


def verify_against_saved(features_csv, us20_dir, tol=1e-9):
    """Fit on the training companies and compare every learned value with the saved joblib and json files."""
    base = Path(us20_dir)
    d123 = base / "123-125" if (base / "123-125").exists() else base
    train_ids = set(pd.read_csv(d123 / "train_ids.csv", dtype=str).iloc[:, 0])
    df = pd.read_csv(features_csv, dtype={"id": str})
    df = df[df["id"].isin(train_ids)].reset_index(drop=True)
    rows, ok_all = [], True
    for kind in ("tree", "linear"):
        saved = _load_saved(d123 / f"us17_preprocess_{kind}_v1.joblib")
        spec = json.loads((d123 / f"us17_preprocess_{kind}_v1.json").read_text())
        p = US17Preprocessor(kind=kind).fit(df)
        checks = {"levels_": p.levels_ == saved["levels_"], "numeric_": p.numeric_ == saved["numeric_"],
                  "continuous_": p.continuous_ == saved["continuous_"], "n_fit_rows_": p.n_fit_rows_ == saved["n_fit_rows_"],
                  "feature_names_out_": p.feature_names_out_ == saved["feature_names_out_"],
                  "output_columns (json)": p.feature_names_out_ == spec["output_columns"]}
        for attr in ("lo_", "hi_", "fill_", "mean_", "sd_"):
            a, b = getattr(p, attr), saved[attr]
            checks[attr] = set(a) == set(b) and all(abs(a[k] - b[k]) <= tol * max(1.0, abs(b[k])) for k in b)
        X = p.transform(df)
        checks["transformed shape"] = X.shape == (len(df), len(p.feature_names_out_))
        if kind == "linear":
            checks["no missing values after linear prep"] = int(X.isna().sum().sum()) == 0
        for k, v in checks.items():
            rows.append({"kind": kind, "check": k, "passed": bool(v)})
            ok_all &= bool(v)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nALL CHECKS PASS" if ok_all else "\nSOME CHECKS FAILED")
    return ok_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check this preprocessor against the saved fitted US17 preprocessors")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--features", required=True)
    ap.add_argument("--us20-dir", default=".")
    a = ap.parse_args()
    raise SystemExit(0 if verify_against_saved(a.features, a.us20_dir) else 1)
