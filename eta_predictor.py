from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def safe_text(v: Any) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def clean_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"(-?\d+\.?\d*)", expand=False),
        errors="coerce"
    )


@dataclass
class ETAFormSchema:
    categorical_fields: List[str]
    numeric_fields: List[str]
    time_fields: List[str]
    defaults: Dict[str, List[str]]


class ETAPredictor:
    """
    Predicts actual restoration time in hours from incident attributes.
    Target used: actual restoration hours derived from restoration datetime - open datetime.
    """

    def __init__(self, df: pd.DataFrame):
        self.raw_df = df.copy()
        self.df = df.copy()
        self.df.columns = [str(c).strip() for c in self.df.columns]
        self.target_col = "__eta_target_hours__"
        self.model = None
        self.mae = None
        self.feature_cols = []
        self.categorical_cols = []
        self.numeric_cols = []
        self.form_fields = [
            "Severity",
            "Client Type",
            "Client Name",
            "Service Type",
            "From Region",
            "To Region",
            "Fault Layer 1",
            "Fault Layer 2",
            "Fault Layer 3",
            "Ring/Chain",
            "TT Open Through",
            "Capacity_Numeric",
            "Open Hour",
            "Open DayOfWeek",
            "Open Month",
        ]
        self._prepare_and_fit()

    def _find_col(self, *cands: str) -> Optional[str]:
        cmap = {
            c.lower()
             .replace(" ", "")
             .replace(".", "")
             .replace("&", "")
             .replace("(", "")
             .replace(")", ""): c
            for c in self.df.columns
        }
        for cand in cands:
            key = cand.lower().replace(" ", "").replace(".", "").replace("&", "").replace("(", "").replace(")", "")
            if key in cmap:
                return cmap[key]
        return None

    def _prepare_and_fit(self):
        open_col = self._find_col("System Date&Time", "Notification Time")
        close_col = self._find_col("Restoration Date & Time", "Restoration System Time")
        duration_col = self._find_col("Total Fault Duration", "Duration (Hours)")

        if open_col:
            self.df[open_col] = pd.to_datetime(self.df[open_col], errors="coerce", format="mixed")
        if close_col:
            self.df[close_col] = pd.to_datetime(self.df[close_col], errors="coerce", format="mixed")

        if open_col and close_col:
            self.df[self.target_col] = (self.df[close_col] - self.df[open_col]).dt.total_seconds() / 3600.0
        elif duration_col:
            self.df[self.target_col] = clean_num(self.df[duration_col])
        else:
            self.df[self.target_col] = np.nan

        self.df[self.target_col] = pd.to_numeric(self.df[self.target_col], errors="coerce")
        self.df = self.df[(self.df[self.target_col].notna()) & (self.df[self.target_col] >= 0)]

        if not self.df.empty:
            q995 = self.df[self.target_col].quantile(0.995)
            if pd.notna(q995):
                self.df = self.df[self.df[self.target_col] <= q995]

        if open_col and open_col in self.df.columns:
            self.df["Open Hour"] = self.df[open_col].dt.hour
            self.df["Open DayOfWeek"] = self.df[open_col].dt.day_name()
            self.df["Open Month"] = self.df[open_col].dt.to_period("M").astype(str)
        else:
            self.df["Open Hour"] = np.nan
            self.df["Open DayOfWeek"] = np.nan
            self.df["Open Month"] = np.nan

        candidate_cols = [
            "Severity", "Client Type", "Client Name", "Service Type", "From Region", "To Region",
            "Fault Layer 1", "Fault Layer 2", "Fault Layer 3", "Ring/Chain", "TT Open Through",
            "Capacity_Numeric", "Open Hour", "Open DayOfWeek", "Open Month"
        ]
        self.feature_cols = [c for c in candidate_cols if c in self.df.columns]
        self.categorical_cols = [c for c in self.feature_cols if self.df[c].dtype == "object"]
        self.numeric_cols = [c for c in self.feature_cols if c not in self.categorical_cols]

        if len(self.df) < 500 or not self.feature_cols:
            self.model = None
            self.mae = None
            return

        X = self.df[self.feature_cols].copy()
        y = self.df[self.target_col].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        numeric_pipe = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])

        categorical_pipe = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipe, self.numeric_cols),
                ("cat", categorical_pipe, self.categorical_cols),
            ],
            remainder="drop",
        )

        reg = HistGradientBoostingRegressor(
            random_state=42,
            learning_rate=0.05,
            max_depth=8,
            max_iter=250,
            min_samples_leaf=20,
        )

        self.model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", reg),
        ])

        self.model.fit(X_train, y_train)
        pred = self.model.predict(X_test)
        self.mae = float(mean_absolute_error(y_test, pred))

    def form_schema(self) -> Dict[str, Any]:
        defaults = {}
        for c in self.categorical_cols:
            vc = self.df[c].astype(str).replace("nan", np.nan).value_counts(dropna=True).head(12)
            defaults[c] = vc.index.astype(str).tolist()

        return {
            "categorical_fields": self.categorical_cols,
            "numeric_fields": self.numeric_cols,
            "time_fields": ["Open Hour", "Open DayOfWeek", "Open Month"],
            "defaults": defaults,
            "trained": self.model is not None,
            "mae": self.mae,
        }

    def _coerce_payload(self, payload: Dict[str, Any]) -> pd.DataFrame:
        row = {}

        for c in self.feature_cols:
            if c in ["Open Hour", "Open DayOfWeek", "Open Month"]:
                row[c] = payload.get(c, None)
            else:
                row[c] = payload.get(c, None)

        for c in self.numeric_cols:
            row[c] = pd.to_numeric(row.get(c, np.nan), errors="coerce")

        open_dt = payload.get("System Date&Time") or payload.get("Notification Time")
        if open_dt:
            dt = pd.to_datetime(open_dt, errors="coerce", format="mixed")
            if pd.notna(dt):
                row["Open Hour"] = int(dt.hour)
                row["Open DayOfWeek"] = dt.day_name()
                row["Open Month"] = str(dt.to_period("M"))
            else:
                row["Open Hour"] = row.get("Open Hour", np.nan)
                row["Open DayOfWeek"] = row.get("Open DayOfWeek", np.nan)
                row["Open Month"] = row.get("Open Month", np.nan)

        return pd.DataFrame([row], columns=self.feature_cols)

    def _fallback(self, payload: Dict[str, Any]) -> float:
        tmp = self.df.copy()
        score = pd.Series(np.ones(len(tmp)), index=tmp.index)

        for field in ["Severity", "Service Type", "From Region", "To Region", "Fault Layer 1", "Fault Layer 2", "Fault Layer 3"]:
            if field in tmp.columns:
                val = payload.get(field)
                if val not in [None, "", np.nan]:
                    score = score * (tmp[field].astype(str).str.lower() == str(val).lower()).map({True: 2.0, False: 1.0})

        tmp["__score__"] = score
        if self.target_col in tmp.columns and not tmp.empty:
            med = tmp.sort_values("__score__", ascending=False)[self.target_col].head(100).median()
            if pd.notna(med):
                return float(med)

        return float(tmp[self.target_col].median()) if self.target_col in tmp.columns and not tmp.empty else 1.0

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.model is None:
            fallback = self._fallback(payload)
            return {
                "ok": True,
                "trained": False,
                "message": "Model was not trained on enough labeled data. Showing fallback estimate.",
                "predicted_hours": round(float(fallback), 3),
                "lower_bound": round(float(max(0, fallback * 0.8)), 3),
                "upper_bound": round(float(fallback * 1.2), 3),
                "mae": None,
            }

        x = self._coerce_payload(payload)
        pred = float(self.model.predict(x)[0])
        pred = max(0.0, pred)
        mae = float(self.mae) if self.mae is not None else max(0.5, pred * 0.25)

        return {
            "ok": True,
            "trained": True,
            "message": "ETA predicted from historical ticket patterns.",
            "predicted_hours": round(pred, 3),
            "lower_bound": round(max(0.0, pred - mae), 3),
            "upper_bound": round(pred + mae, 3),
            "mae": round(mae, 3),
        }