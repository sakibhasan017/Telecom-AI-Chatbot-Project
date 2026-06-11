
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower().strip())


def safe_dt(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except Exception:
        return pd.to_datetime(series, errors="coerce", infer_datetime_format=True)


def json_safe_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.to_datetime(value, errors="coerce").isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value.item() if hasattr(value, "item") else value


def json_safe_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        elif pd.api.types.is_float_dtype(out[c]):
            
            out[c] = out[c].replace([float("inf"), float("-inf")], np.nan)
            out[c] = out[c].astype(object)
            out[c] = out[c].where(out[c].notna(), other=None)
        else:
            out[c] = out[c].map(json_safe_value)
    return out.to_dict(orient="records")


# ---------------------------------------------------------------------------
# ID normalisation  (shared between lookup and search)
# ---------------------------------------------------------------------------

_ID_PREFIX_RE = re.compile(
    r"^\s*(scrid|tt\s*no|ttno|ticket\s*no|ticketno)\s*[:=]\s*",
    flags=re.IGNORECASE,
)

_FIELD_VALUE_RE = re.compile(
    r"^\s*([A-Za-z0-9 _&()\./:-]+?)\s*[:=]\s*(.+?)\s*$"
)

def strip_prefix_token(text: Any) -> str:
    
    s = "" if text is None else str(text).strip()
    if not s:
        return s
    s = _ID_PREFIX_RE.sub("", s).strip()
    s = s.strip("'\"`")
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".")[0]
    return s


def normalize_id_value(value: Any) -> str:
    return strip_prefix_token(value).lower()


def normalize_id_series(series: pd.Series) -> pd.Series:
    def _norm(x):
        if pd.isna(x):
            return np.nan
        return normalize_id_value(x)
    return series.map(_norm)


# ---------------------------------------------------------------------------
# Column-role bookkeeping
# ---------------------------------------------------------------------------

@dataclass
class ColumnGuess:
    tt_col: Optional[str] = None
    scrid_col: Optional[str] = None
    district_col: Optional[str] = None
    open_col: Optional[str] = None
    close_col: Optional[str] = None
    duration_cols: List[str] = field(default_factory=list)

    def id_cols(self) -> List[str]:
        return [c for c in (self.tt_col, self.scrid_col) if c]


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class TelecomSearchEngine:
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df.columns = [str(c).strip() for c in self.df.columns]
        self._col_map: Dict[str, str] = {normalize_name(c): c for c in self.df.columns}
        self.guess = self._guess_columns()
        self._prepare()

    # ------------------------------------------------------------------
    # Column discovery
    # ------------------------------------------------------------------

    @property
    def columns(self) -> List[str]:
        return list(self.df.columns)

    def _find_col(self, target: str) -> Optional[str]:
        return self._col_map.get(normalize_name(target))

    def _guess_columns(self) -> ColumnGuess:
        _first = lambda candidates: next(
            (self._find_col(c) for c in candidates if self._find_col(c)), None
        )
        return ColumnGuess(
            tt_col=_first(["TT No", "TT No.", "Ticket No", "TT", "Ticket Number"]),
            scrid_col=_first(["SCRID", "Scrid", "Service Request ID", "Service Request", "SCR ID"]),
            district_col=_first(["District", "From Region", "To Region", "Region", "Area", "Zone"]),
            open_col=_first(["System Date&Time", "Notification Time", "TT Open Time", "Open Time", "Created Time", "Raised Time"]),
            close_col=_first(["Restoration Date & Time", "Restoration System Time", "Close Time", "Resolved Time", "TT Close Time"]),
            duration_cols=[
                c for c in self.df.columns
                if any(k in c.lower() for k in ["duration", "mttr", "downtime", "repair time", "repairtime"])
            ],
        )

    # ------------------------------------------------------------------
    # Preparation
    # ------------------------------------------------------------------

    def _prepare(self) -> None:
        for col in self.df.columns:
            if self.df[col].dtype == object:
                self.df[col] = (
                    self.df[col]
                    .astype(str)
                    .str.strip()
                    .replace({
                        "nan": np.nan, "None": np.nan, "NULL": np.nan,
                        "null": np.nan, "N/A": np.nan, "-": np.nan,
                    })
                    .str.replace(r"\s+", " ", regex=True)
                )

        # Datetime columns
        for col in [self.guess.open_col, self.guess.close_col]:
            if col and col in self.df.columns:
                self.df[col] = safe_dt(self.df[col])

        # Duration / numeric columns
        for col in self.guess.duration_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(
                    self.df[col].astype(str).str.extract(r"(-?\d+\.?\d*)", expand=False),
                    errors="coerce",
                )

        # Normalised ID helpers
        if self.guess.tt_col and self.guess.tt_col in self.df.columns:
            self.df["__tt_norm__"] = normalize_id_series(self.df[self.guess.tt_col])
        if self.guess.scrid_col and self.guess.scrid_col in self.df.columns:
            self.df["__scrid_norm__"] = normalize_id_series(self.df[self.guess.scrid_col])

        # Computed MTTR
        if (
            self.guess.open_col and self.guess.close_col
            and self.guess.open_col in self.df.columns
            and self.guess.close_col in self.df.columns
        ):
            self.df["MTTR_Hours"] = (
                self.df[self.guess.close_col] - self.df[self.guess.open_col]
            ).dt.total_seconds() / 3_600.0

    # ------------------------------------------------------------------
    # Schema / field metadata
    # ------------------------------------------------------------------

    def schema(self) -> Dict[str, Any]:
        return {
            "columns": self.columns,
            "tt_col": self.guess.tt_col,
            "scrid_col": self.guess.scrid_col,
            "district_col": self.guess.district_col,
            "open_col": self.guess.open_col,
            "close_col": self.guess.close_col,
            "duration_cols": self.guess.duration_cols,
            "numeric_cols": [c for c in self.df.columns if pd.api.types.is_numeric_dtype(self.df[c])],
            "datetime_cols": [c for c in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[c])],
            "total_rows": len(self.df),
        }

    def suggest_fields(self) -> List[Dict[str, str]]:
        role_map: Dict[str, str] = {}
        if self.guess.tt_col:
            role_map[self.guess.tt_col] = "tt_id"
        if self.guess.scrid_col:
            role_map[self.guess.scrid_col] = "scr_id"
        if self.guess.district_col:
            role_map[self.guess.district_col] = "district"
        if self.guess.open_col:
            role_map[self.guess.open_col] = "open_time"
        if self.guess.close_col:
            role_map[self.guess.close_col] = "close_time"
        for c in self.guess.duration_cols:
            role_map[c] = "duration"

        result = []
        for col in self.columns:
            if col.startswith("__"):
                continue
            dtype = str(self.df[col].dtype)
            result.append({
                "name": col,
                "role": role_map.get(col, ""),
                "dtype": dtype,
            })
        return result

    # ------------------------------------------------------------------
    # Exact ticket lookup
    # ------------------------------------------------------------------

    def _ticket_mask(
        self,
        ticket_no: Any = None,
        scrid: Any = None,
    ) -> Tuple[pd.Series, str]:
        if ticket_no is not None and str(ticket_no).strip():
            if not self.guess.tt_col:
                return pd.Series(False, index=self.df.index), "TT No column was not detected."
            key = normalize_id_value(ticket_no)
            norm = self.df.get("__tt_norm__", normalize_id_series(self.df[self.guess.tt_col]))
            return norm.astype(str) == key, "TT No"

        if scrid is not None and str(scrid).strip():
            if not self.guess.scrid_col:
                return pd.Series(False, index=self.df.index), "SCRID column was not detected."
            key = normalize_id_value(scrid)
            norm = self.df.get("__scrid_norm__", normalize_id_series(self.df[self.guess.scrid_col]))
            return norm.astype(str) == key, "SCRID"

        return pd.Series(False, index=self.df.index), "Provide TT No or SCRID."

    def lookup_ticket(
        self,
        ticket_no: Any = None,
        scrid: Any = None,
    ) -> Dict[str, Any]:
        if ticket_no is None and scrid is None:
            return {"ok": False, "message": "Provide TT No or SCRID.", "rows": []}

        ticket_no = strip_prefix_token(ticket_no) if ticket_no not in (None, "") else None
        scrid = strip_prefix_token(scrid) if scrid not in (None, "") else None

        mask, label = self._ticket_mask(ticket_no=ticket_no, scrid=scrid)
        if "Provide TT No or SCRID." in label:
            return {"ok": False, "message": label, "rows": []}

        temp = self.df.loc[mask].copy()

        if temp.empty and ticket_no is not None and scrid is None:
            key = normalize_id_value(ticket_no)
            tt_series = self.df.get("__tt_norm__", pd.Series(dtype="object", index=self.df.index))
            sc_series = self.df.get("__scrid_norm__", pd.Series(dtype="object", index=self.df.index))
            temp = self.df[tt_series.astype(str).eq(key) | sc_series.astype(str).eq(key)].copy()

        if temp.empty:
            return {"ok": True, "message": "No matching records found.", "rows": []}

        return {
            "ok": True,
            "message": f"Found {len(temp)} matching record(s).",
            "rows": json_safe_records(temp),
            "columns": list(temp.columns),
        }

    # ------------------------------------------------------------------
    # Low-level match helpers
    # ------------------------------------------------------------------

    def _is_id_col(self, col: str) -> bool:
        return col in self.guess.id_cols()

    def _apply_text_match(self, series: pd.Series, value: str, op: str) -> pd.Series:
        s = series.astype(str).fillna("")
        v = str(value)
        if op == "contains":
            return s.str.contains(re.escape(v), case=False, na=False, regex=True)
        if op == "equals":
            return s.str.lower().str.strip().eq(v.lower().strip())
        if op == "startswith":
            return s.str.lower().str.startswith(v.lower().strip(), na=False)
        if op == "endswith":
            return s.str.lower().str.endswith(v.lower().strip(), na=False)
        return pd.Series(False, index=series.index)

    def _apply_id_match(self, series: pd.Series, value: Any, op: str) -> pd.Series:
        key = normalize_id_value(value)
        norm = series.map(normalize_id_value)
        if op == "equals":
            return norm.eq(key)
        if op == "contains":
            return norm.str.contains(re.escape(key), na=False, regex=True)
        if op == "startswith":
            return norm.str.startswith(key, na=False)
        if op == "endswith":
            return norm.str.endswith(key, na=False)
        return pd.Series(False, index=series.index)

    def _apply_numeric_match(
        self, series: pd.Series, value: Any, op: str
    ) -> Tuple[pd.Series, Optional[str]]:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return pd.Series(False, index=series.index), f"Cannot convert '{value}' to a number."
        ops = {"gt": series.__gt__, "gte": series.__ge__, "lt": series.__lt__, "lte": series.__le__}
        if op not in ops:
            return pd.Series(False, index=series.index), f"Unsupported numeric operator '{op}'."
        return ops[op](num), None

    def _apply_date_match(
        self, series: pd.Series, value: Any, op: str
    ) -> Tuple[pd.Series, Optional[str]]:
        try:
            dt = pd.to_datetime(value)
        except Exception:
            return pd.Series(False, index=series.index), f"Cannot parse '{value}' as a date."
        ops = {"gt": series.__gt__, "gte": series.__ge__, "lt": series.__lt__, "lte": series.__le__, "equals": series.__eq__}
        if op not in ops:
            return pd.Series(False, index=series.index), f"Unsupported date operator '{op}'."
        return ops[op](dt), None

    # ------------------------------------------------------------------
    # Single-condition mask builder (used by both search() and multi-filter)
    # ------------------------------------------------------------------

    def _build_condition_mask(
        self,
        df: pd.DataFrame,
        field: str,
        op: str,
        value: Any,
    ) -> Tuple[pd.Series, Optional[str]]:
        if field not in df.columns:
            return pd.Series(False, index=df.index), f"Column '{field}' not found."

        series = df[field]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)
        is_id = self._is_id_col(field)
        text_ops = {"contains", "equals", "startswith", "endswith"}
        numeric_ops = {"gt", "gte", "lt", "lte"}

        if is_id:
            if op not in text_ops:
                return pd.Series(False, index=df.index), (
                    f"Operator '{op}' is not valid for ID column '{field}'. "
                    f"Use: {sorted(text_ops)}"
                )
            return self._apply_id_match(series, value, op), None

        if is_datetime:
            if op not in numeric_ops | {"equals"}:
                return pd.Series(False, index=df.index), (
                    f"Operator '{op}' is not valid for datetime column '{field}'. "
                    f"Use: gt, gte, lt, lte, equals"
                )
            return self._apply_date_match(series, value, op)

        if is_numeric:
            if op in numeric_ops:
                return self._apply_numeric_match(series, value, op)
            if op in text_ops:
                return self._apply_text_match(series.astype(str), value, op), None
            return pd.Series(False, index=df.index), f"Unsupported operator '{op}' for numeric field '{field}'."

        # Default: text column
        if op not in text_ops:
            return pd.Series(False, index=df.index), (
                f"Operator '{op}' is not valid for text column '{field}'. "
                f"Use: {sorted(text_ops)}"
            )
        return self._apply_text_match(series, value, op), None

    # ------------------------------------------------------------------
    # "All fields" full-text search
    # ------------------------------------------------------------------

    def _fulltext_mask(self, df: pd.DataFrame, term: str) -> pd.Series:
        mask = pd.Series(False, index=df.index)
        q = re.escape(term.lower())
        for c in df.columns:
            if c.startswith("__"):
                continue
            mask = mask | df[c].astype(str).str.contains(q, case=False, na=False, regex=True)
        return mask

    # ------------------------------------------------------------------
    # Value / query pre-processing: detect "FIELD=VALUE" token
    # ------------------------------------------------------------------

    def _resolve_field_value(
        self,
        field: str,
        value: Any,
        query: str,
    ) -> Tuple[str, Any, str]:
        
        value_str = "" if value is None else str(value).strip()

        # --- Rule 1: value box contains "FIELD=VALUE" ---
        if value_str and field == "all":
            m = _FIELD_VALUE_RE.match(value_str)
            if m:
                candidate = m.group(1).strip()
                matched = self._find_col(candidate)
                if matched:
                    return matched, strip_prefix_token(m.group(2).strip()), query

            # --- Rule 3: field=="all", plain value → use as full-text term ---
            # Move value into query so _fulltext_mask picks it up.
            effective_query = value_str if not query else query
            return field, None, effective_query

        # --- Rule 2: query box contains "FIELD=VALUE" ---
        if query and field == "all" and not value_str:
            m = _FIELD_VALUE_RE.match(query)
            if m:
                candidate = m.group(1).strip()
                matched = self._find_col(candidate)
                if matched:
                    return matched, strip_prefix_token(m.group(2).strip()), ""

        # No change
        return field, strip_prefix_token(value_str) if value_str else value, query

    # ------------------------------------------------------------------
    # Advanced search
    # ------------------------------------------------------------------

    def search(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        
        query = str(payload.get("query") or "").strip()
        field = payload.get("field") or "all"
        op = (payload.get("operator") or "contains").lower()
        value = payload.get("value")
        extra_filters: List[Dict[str, Any]] = payload.get("filters") or []
        from_date = payload.get("from_date")
        to_date = payload.get("to_date")
        sort_field = payload.get("sort_field") or None
        sort_dir = (payload.get("sort_dir") or "desc").lower()
        limit = int(payload.get("limit") or 50)
        offset = max(int(payload.get("offset") or 0), 0)
        select_cols: Optional[List[str]] = payload.get("columns") or None

        df = self.df.copy()

        # ── Step 1: "FIELD=VALUE" tokens in value/query ──────────────
        field, value, query = self._resolve_field_value(field, value, query)

        # ── Step 2: Primary field filter ─────────────────────────────────────
        if field != "all" and field in df.columns and value not in (None, ""):
            mask, err = self._build_condition_mask(df, field, op, value)
            if err:
                return {"ok": False, "message": err, "rows": [], "columns": []}
            df = df[mask]

        elif query:
            df = df[self._fulltext_mask(df, query)]

        # ── Step 3: Extra filters (AND-joined) ────────────────────────────────
        for f_spec in extra_filters:
            f_field = f_spec.get("field", "")
            f_op = (f_spec.get("operator") or f_spec.get("op") or "contains").lower()
            f_value = f_spec.get("value")
            if not f_field or f_field not in df.columns or f_value in (None, ""):
                continue
            f_value = strip_prefix_token(f_value)
            mask, err = self._build_condition_mask(df, f_field, f_op, f_value)
            if err:
                return {"ok": False, "message": f"Filter on '{f_field}': {err}", "rows": [], "columns": []}
            df = df[mask]

        # ── Step 4: Date-range filter ─────────────────────────────────────────
        if (from_date or to_date) and self.guess.open_col and self.guess.open_col in df.columns:
            if from_date:
                try:
                    lower = pd.to_datetime(from_date)
                    df = df.loc[df[self.guess.open_col] >= lower]
                except Exception:
                    return {"ok": False, "message": f"Cannot parse from_date '{from_date}'.", "rows": [], "columns": []}
            if to_date:
                try:
                    upper = pd.to_datetime(to_date)
                    df = df.loc[df[self.guess.open_col] <= upper]
                except Exception:
                    return {"ok": False, "message": f"Cannot parse to_date '{to_date}'.", "rows": [], "columns": []}

        # ── Step 5: Sort ──────────────────────────────────────────────────────
        if sort_field and sort_field in df.columns:
            df = df.sort_values(sort_field, ascending=(sort_dir == "asc"))

        total_matched = len(df)

        # ── Step 6: Pagination ────────────────────────────────────────────────
        df = df.iloc[offset: offset + limit] if limit > 0 else df.iloc[offset:]

        # ── Step 7: Column selection ──────────────────────────────────────────
        if select_cols:
            valid_cols = [c for c in select_cols if c in df.columns]
            if not valid_cols:
                return {
                    "ok": False,
                    "message": f"None of the requested columns exist: {select_cols}",
                    "rows": [],
                    "columns": [],
                }
            df = df[valid_cols]

        # Strip internal helper columns from output
        output_df = df[[c for c in df.columns if not c.startswith("__")]]

        return {
            "ok": True,
            "message": f"{total_matched} row(s) matched; returning {len(output_df)} (offset={offset}, limit={limit}).",
            "total_matched": total_matched,
            "offset": offset,
            "limit": limit,
            "rows": json_safe_records(output_df),
            "columns": list(output_df.columns),
        }

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def aggregate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        
        group_field = payload.get("group_field")
        agg_field = payload.get("agg_field") or ""
        agg_func = (payload.get("agg_func") or "count").lower()
        sort_dir = (payload.get("sort_dir") or "desc").lower()
        limit = int(payload.get("limit") or 20)

        if not group_field or group_field not in self.df.columns:
            return {"ok": False, "message": "Select a valid group field.", "rows": [], "columns": []}

        df = self.df.copy()

        if agg_func == "count":
            if agg_field and agg_field in df.columns:
                out = df.groupby(group_field)[agg_field].count().reset_index(name=f"count_{agg_field}")
                sort_col = f"count_{agg_field}"
            else:
                out = df.groupby(group_field).size().reset_index(name="count")
                sort_col = "count"

        else:
            if not agg_field or agg_field not in df.columns:
                return {"ok": False, "message": "Select a valid aggregation field.", "rows": [], "columns": []}

            numeric = pd.to_numeric(df[agg_field], errors="coerce")
            temp = df.copy()
            temp[agg_field] = numeric

            _agg_map = {
                "sum": ("sum", f"sum_{agg_field}"),
                "mean": ("mean", f"mean_{agg_field}"),
                "median": ("median", f"median_{agg_field}"),
                "min": ("min", f"min_{agg_field}"),
                "max": ("max", f"max_{agg_field}"),
            }
            if agg_func not in _agg_map:
                return {
                    "ok": False,
                    "message": f"Unsupported aggregate function '{agg_func}'. "
                               f"Valid: count, sum, mean, median, min, max",
                    "rows": [],
                    "columns": [],
                }
            fn, sort_col = _agg_map[agg_func]
            out = getattr(temp.groupby(group_field)[agg_field], fn)().reset_index(name=sort_col)

        out = out.sort_values(sort_col, ascending=(sort_dir == "asc")).head(limit)
        return {
            "ok": True,
            "message": f"Aggregation complete: {len(out)} group(s).",
            "rows": json_safe_records(out),
            "columns": list(out.columns),
        }

    # ------------------------------------------------------------------
    # MTTR analysis
    # ------------------------------------------------------------------

    def mttr_by_group(self, group_field: Optional[str] = None) -> Dict[str, Any]:
        """Return MTTR statistics grouped by district or any categorical column."""
        if not group_field or group_field not in self.df.columns:
            group_field = self.guess.district_col

        if not group_field or group_field not in self.df.columns:
            return {"ok": False, "message": "No valid district/group field detected.", "rows": [], "columns": []}

        if "MTTR_Hours" not in self.df.columns:
            return {
                "ok": False,
                "message": "MTTR_Hours could not be computed. Check open/close date columns.",
                "rows": [],
                "columns": [],
            }

        temp = self.df[[group_field, "MTTR_Hours"]].dropna(subset=[group_field, "MTTR_Hours"])
        temp = temp[temp["MTTR_Hours"] >= 0]

        if temp.empty:
            return {"ok": False, "message": "No valid MTTR records found.", "rows": [], "columns": []}

        out = (
            temp.groupby(group_field)["MTTR_Hours"]
            .agg(
                Ticket_Count="count",
                Total_MTTR_Hours="sum",
                Average_MTTR_Hours="mean",
                Median_MTTR_Hours="median",
                Max_MTTR_Hours="max",
            )
            .reset_index()
            .sort_values("Average_MTTR_Hours", ascending=False)
        )

        return {
            "ok": True,
            "message": f"MTTR analysis completed for '{group_field}'.",
            "rows": json_safe_records(out),
            "columns": list(out.columns),
        }

    # ------------------------------------------------------------------
    # Date histogram (new)
    # ------------------------------------------------------------------

    def date_histogram(
        self,
        period: str = "day",
        date_col: Optional[str] = None,
    ) -> Dict[str, Any]:
        _freq_map = {"day": "D", "week": "W", "month": "ME", "year": "YE"}
        freq = _freq_map.get(period.lower())
        if not freq:
            return {
                "ok": False,
                "message": f"Invalid period '{period}'. Valid: day, week, month, year.",
                "rows": [],
                "columns": [],
            }

        col = date_col or self.guess.open_col
        if not col or col not in self.df.columns:
            return {"ok": False, "message": "No datetime column available for histogram.", "rows": [], "columns": []}

        dt_series = self.df[col]
        if not pd.api.types.is_datetime64_any_dtype(dt_series):
            dt_series = safe_dt(dt_series)

        counts = (
            dt_series.dropna()
            .dt.to_period(freq[0])          
            .value_counts()
            .sort_index()
            .reset_index()
        )
        counts.columns = ["period", "ticket_count"]
        counts["period"] = counts["period"].astype(str)

        return {
            "ok": True,
            "message": f"{len(counts)} bucket(s) for period='{period}'.",
            "rows": json_safe_records(counts),
            "columns": list(counts.columns),
        }