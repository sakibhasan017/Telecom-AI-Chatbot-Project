from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def normalize_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower().strip())


def safe_strip(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    if s.lower() in {"nan", "none", "null", "n/a", "na", "-"}:
        return ""
    return s


def safe_dt(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except Exception:
        return pd.to_datetime(series, errors="coerce", infer_datetime_format=True)


def clean_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"(-?\d+\.?\d*)", expand=False),
        errors="coerce",
    )


def json_safe_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        ts = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(ts) else ts.isoformat(sep=" ")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def json_safe_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []

    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        else:
            out[c] = out[c].map(json_safe_value)
    return out.to_dict(orient="records")


# ---------------------------------------------------------------------
# Response wrapper
# ---------------------------------------------------------------------

@dataclass
class ResponseBundle:
    ok: bool
    answer: str
    highlights: List[str]
    table: List[Dict[str, Any]]
    chart: Optional[Dict[str, Any]]
    message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "answer": self.answer,
            "highlights": self.highlights,
            "table": self.table,
            "chart": self.chart,
            "message": self.message or self.answer,
        }


# ---------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------

class TelecomChatbotEngine:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df.columns = [str(c).strip() for c in self.df.columns]
        self.col_map: Dict[str, str] = {normalize_name(c): c for c in self.df.columns}
        self._prepare()

    # -------------------------
    # Column helpers
    # -------------------------

    def _find_col(self, target: str) -> Optional[str]:
        return self.col_map.get(normalize_name(target))

    def _tt_col(self) -> Optional[str]:
        return self._find_col("TT No")

    def _scrid_col(self) -> Optional[str]:
        return self._find_col("SCRID")

    def _district_col(self) -> Optional[str]:
        for c in ["District", "From Region", "To Region", "Region", "Area", "Zone"]:
            col = self._find_col(c)
            if col:
                return col
        return None

    def _main_time_col(self) -> Optional[str]:
        for c in ["System Date&Time", "Notification Time", "TT Open Time", "Open Time", "Created Time", "Raised Time"]:
            col = self._find_col(c)
            if col and pd.api.types.is_datetime64_any_dtype(self.df[col]) and self.df[col].notna().sum() > 0:
                return col
        return None

    def _close_time_col(self) -> Optional[str]:
        for c in ["Restoration Date & Time", "Restoration System Time", "Close Time", "Resolved Time", "TT Close Time"]:
            col = self._find_col(c)
            if col and pd.api.types.is_datetime64_any_dtype(self.df[col]) and self.df[col].notna().sum() > 0:
                return col
        return None

    def _duration_col(self) -> Optional[str]:
        candidates = [
            "MTTR_Hours",
            "Total Fault Duration",
            "Duration (Hours)",
            "Total Fault Duration.1",
            "Resolution Gap Hours",
            "Notification To Restoration Hours",
        ]
        for c in candidates:
            col = c if c == "MTTR_Hours" else self._find_col(c)
            if col and col in self.df.columns:
                s = pd.to_numeric(self.df[col], errors="coerce")
                if s.notna().sum() > 0:
                    return col
        return None

    def _first_token(self, value: Any) -> str:
        toks = self._tokenize(value)
        return toks[0] if toks else ""

    # -------------------------
    # Preparation
    # -------------------------

    def _prepare(self) -> None:
        for col in self.df.columns:
            if self.df[col].dtype == object:
                self.df[col] = (
                    self.df[col]
                    .astype(str)
                    .str.strip()
                    .replace({
                        "nan": np.nan,
                        "None": np.nan,
                        "NULL": np.nan,
                        "null": np.nan,
                        "N/A": np.nan,
                        "-": np.nan,
                    })
                    .str.replace(r"\s+", " ", regex=True)
                )

        # Parse likely datetime columns
        for col in self.df.columns:
            low = col.lower()
            if any(k in low for k in ["date", "time", "timestamp"]):
                if col not in ["TTOpenBy", "TTClosedBy", "Restoration Confirm by"]:
                    parsed = safe_dt(self.df[col])
                    if parsed.notna().sum() > 0:
                        self.df[col] = parsed

        # Parse likely numeric duration columns
        for col in self.df.columns:
            low = col.lower()
            if any(k in low for k in ["duration", "mttr", "downtime", "repair time", "fault duration"]):
                if not pd.api.types.is_datetime64_any_dtype(self.df[col]):
                    self.df[col] = clean_num(self.df[col])

        # Normalized IDs
        if self._tt_col() and self._tt_col() in self.df.columns:
            self.df["__tt_norm__"] = self.df[self._tt_col()].map(self._normalize_id_value)
        if self._scrid_col() and self._scrid_col() in self.df.columns:
            self.df["__scrid_norm__"] = self.df[self._scrid_col()].map(self._normalize_id_value)

        # Derived MTTR
        open_col = self._main_time_col()
        close_col = self._close_time_col()
        if open_col and close_col and open_col in self.df.columns and close_col in self.df.columns:
            self.df["MTTR_Hours"] = (self.df[close_col] - self.df[open_col]).dt.total_seconds() / 3600.0

        if "MTTR_Hours" not in self.df.columns:
            dcol = self._duration_col()
            if dcol:
                self.df["MTTR_Hours"] = pd.to_numeric(self.df[dcol], errors="coerce")

    def _normalize_id_value(self, value: Any) -> str:
        s = safe_strip(value)
        if not s:
            return ""
        s = re.sub(r"^\s*(scrid|tt\s*no|ttno|ticket\s*no|ticketno)\s*[:=]\s*", "", s, flags=re.IGNORECASE)
        s = s.strip("'\"`")
        s = re.sub(r"\s+", "", s)
        if re.fullmatch(r"\d+\.0+", s):
            s = s.split(".")[0]
        return s.lower()

    # -------------------------
    # Schema
    # -------------------------

    def schema(self) -> Dict[str, Any]:
        return {
            "columns": list(self.df.columns),
            "tt_col": self._tt_col(),
            "scrid_col": self._scrid_col(),
            "district_col": self._district_col(),
            "open_col": self._main_time_col(),
            "close_col": self._close_time_col(),
            "duration_cols": [
                c for c in self.df.columns
                if any(k in c.lower() for k in ["duration", "mttr", "downtime", "repair time", "fault duration"])
            ],
            "total_rows": int(len(self.df)),
        }

    # -------------------------
    # Tokenizer / intent helpers
    # -------------------------

    def _tokenize(self, text: Any) -> List[str]:
        text = str(text).lower()
        text = re.sub(r"([a-z])([0-9])", r"\1 \2", text)
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return [t for t in text.split() if t]

    def _extract_layer_no(self, question: str) -> Optional[int]:
        q = str(question).lower()
        m = re.search(r"layer\s*([123])", q)
        if m:
            return int(m.group(1))
        m = re.search(r"layer([123])", q)
        if m:
            return int(m.group(1))
        return None

    def _detect_intent(self, question: str) -> Tuple[str, Optional[int]]:
        q = str(question).lower()
        tokens = set(self._tokenize(q))
        layer_no = self._extract_layer_no(q)

        is_compare = any(k in tokens for k in {"compare", "between", "vs", "versus"})
        has_region = any(k in tokens for k in {"region", "regions", "district", "districts", "zone", "zones", "area", "areas"})
        has_client = any(k in tokens for k in {"client", "clients"})
        has_service = any(k in tokens for k in {"service", "services"})
        has_team = any(k in tokens for k in {"team", "teams"})
        has_root = any(k in tokens for k in {"root", "cause", "causes", "reason", "fault"})

        if is_compare and has_region:
            return "compare_region", None
        if is_compare and has_client:
            return "compare_client", None
        if is_compare and has_service:
            return "compare_service", None
        if is_compare and has_team:
            return "compare_team", None

        # Improvement should be checked before generic region/client/service
        if any(k in tokens for k in {"improvement", "improve", "weak", "urgent", "proactive", "preventive", "monitoring", "bottleneck"}):
            return "improvement", None

        if any(k in tokens for k in {"future", "risk", "risks", "predict", "prediction", "likely"}):
            return "risk", None

        if has_root:
            if layer_no in {1, 2, 3} or "layer" in tokens:
                return "root_cause_layer", layer_no
            return "root_cause_primary", None

        if has_region:
            return "region", None
        if has_client:
            return "client", None
        if has_service:
            return "service", None

        if any(k in tokens for k in {"performance", "sla", "status", "open", "closed", "ticket", "tickets", "restore", "restoration", "resolve", "resolved"}):
            return "performance", None

        if any(k in tokens for k in {"trend", "trends", "pattern", "patterns", "recurring", "time", "day", "days", "hour", "hours", "month", "months", "night", "daytime"}):
            return "trend", None

        if any(k in tokens for k in {"summary", "summarize", "overall", "overview"}):
            return "summary", None

        return "summary", None

    def _metric_from_question(self, question: str) -> str:
        q = str(question).lower()
        tokens = set(self._tokenize(q))

        if "critical" in tokens:
            return "critical_count"

        count_words = {"count", "counts", "number", "numbers", "frequency", "frequencies", "incident", "incidents", "outage", "outages"}
        duration_words = {"downtime", "duration", "restore", "restoration", "repair", "mttr", "time", "performance", "response", "slow", "slowest", "longest", "reliability"}

        if any(k in tokens for k in count_words) and not any(k in tokens for k in duration_words):
            return "count"

        if any(k in tokens for k in duration_words):
            return "duration"

        return "duration"

    # -------------------------
    # Entity matching
    # -------------------------

    def _rank_labels(self, question: str, labels: List[str], top_n: int = 5, min_score: float = 0.35) -> List[str]:
        q_tokens = set(self._tokenize(question))
        q_norm = normalize_name(question)

        counts = pd.Series(labels).value_counts().to_dict()
        scored: List[Tuple[str, float, int]] = []

        for label in labels:
            label = safe_strip(label)
            if not label:
                continue
            l_tokens = set(self._tokenize(label))
            if not l_tokens:
                continue

            nlabel = normalize_name(label)
            score = 0.0

            if nlabel and nlabel in q_norm:
                score = 3.0
            else:
                overlap = len(q_tokens & l_tokens)
                if overlap:
                    score = overlap / max(len(l_tokens), 1)

            if score >= min_score:
                scored.append((label, score, int(counts.get(label, 0))))

        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)

        out: List[str] = []
        for label, _, _ in scored:
            if label not in out:
                out.append(label)
            if len(out) >= top_n:
                break
        return out

    # -------------------------
    # Data frames for comparison
    # -------------------------

    def _region_long_frame(self) -> pd.DataFrame:
        dcol = self._duration_col()
        if not dcol:
            return pd.DataFrame(columns=["group", "duration", "severity", "ticket_id"])

        sev_col = self._find_col("Severity")
        tt_col = self._tt_col()
        src_cols = [self._find_col("From Region"), self._find_col("To Region")]
        frames = []

        for src in src_cols:
            if not src:
                continue
            use_cols = [src, dcol]
            if sev_col:
                use_cols.append(sev_col)
            if tt_col:
                use_cols.append(tt_col)

            tmp = self.df[use_cols].copy()
            rename_map = {src: "group", dcol: "duration"}
            if sev_col:
                rename_map[sev_col] = "severity"
            if tt_col:
                rename_map[tt_col] = "ticket_id"
            tmp = tmp.rename(columns=rename_map)
            tmp["group"] = tmp["group"].astype(str)
            tmp["duration"] = pd.to_numeric(tmp["duration"], errors="coerce")
            frames.append(tmp)

        if not frames:
            return pd.DataFrame(columns=["group", "duration", "severity", "ticket_id"])

        out = pd.concat(frames, ignore_index=True, sort=False)
        out = out.dropna(subset=["group", "duration"])

        if "ticket_id" in out.columns:
            out = out.drop_duplicates(subset=["ticket_id", "group"])
        else:
            out = out.drop_duplicates(subset=["group", "duration"])

        return out

    def _simple_group_frame(self, col: Optional[str]) -> pd.DataFrame:
        dcol = self._duration_col()
        if not col or not dcol or col not in self.df.columns:
            return pd.DataFrame(columns=["group", "duration", "severity", "ticket_id"])

        sev_col = self._find_col("Severity")
        tt_col = self._tt_col()
        use_cols = [col, dcol]
        if sev_col:
            use_cols.append(sev_col)
        if tt_col:
            use_cols.append(tt_col)

        tmp = self.df[use_cols].copy()
        rename_map = {col: "group", dcol: "duration"}
        if sev_col:
            rename_map[sev_col] = "severity"
        if tt_col:
            rename_map[tt_col] = "ticket_id"
        tmp = tmp.rename(columns=rename_map)
        tmp["group"] = tmp["group"].astype(str)
        tmp["duration"] = pd.to_numeric(tmp["duration"], errors="coerce")
        tmp = tmp.dropna(subset=["group", "duration"])

        if "ticket_id" in tmp.columns:
            tmp = tmp.drop_duplicates(subset=["ticket_id", "group"])
        else:
            tmp = tmp.drop_duplicates(subset=["group", "duration"])

        return tmp

    def _aggregate_compare_frame(self, frame: pd.DataFrame, metric: str) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame()

        frame = frame.copy()
        frame["group"] = frame["group"].astype(str)

        if metric == "critical_count":
            if "severity" not in frame.columns:
                return pd.DataFrame()
            crit = frame[frame["severity"].astype(str).str.contains("critical", case=False, na=False)]
            if crit.empty:
                return pd.DataFrame(columns=["group", "critical_count"])
            out = crit.groupby("group").size().reset_index(name="critical_count")
            out = out.sort_values("critical_count", ascending=False)
            return out

        if metric == "count":
            out = frame.groupby("group").size().reset_index(name="incident_count")
            out = out.sort_values("incident_count", ascending=False)
            return out

        # duration
        out = frame.groupby("group")["duration"].agg(["count", "mean", "median", "max"]).reset_index()
        out = out.sort_values("mean", ascending=False)
        return out

    def _compare_chart(self, grp: pd.DataFrame, metric: str) -> Optional[Dict[str, Any]]:
        if grp is None or grp.empty:
            return None

        if metric == "critical_count":
            return {
                "title": "Critical incidents comparison",
                "labels": grp["group"].astype(str).tolist(),
                "values": pd.to_numeric(grp["critical_count"], errors="coerce").fillna(0).astype(float).tolist(),
            }

        if metric == "count":
            return {
                "title": "Incident count comparison",
                "labels": grp["group"].astype(str).tolist(),
                "values": pd.to_numeric(grp["incident_count"], errors="coerce").fillna(0).astype(float).tolist(),
            }

        return {
            "title": "Downtime comparison",
            "labels": grp["group"].astype(str).tolist(),
            "values": pd.to_numeric(grp["mean"], errors="coerce").fillna(0).astype(float).tolist(),
        }

    # -------------------------
    # Bundle summaries
    # -------------------------

    def _bundle(self, answer: str, highlights=None, table=None, chart=None, ok=True) -> Dict[str, Any]:
        return ResponseBundle(
            ok=ok,
            answer=answer,
            highlights=highlights or [],
            table=table or [],
            chart=chart,
            message=answer,
        ).to_dict()

    def _chart_from_counts(self, counts: pd.Series, title: str) -> Dict[str, Any]:
        if counts is None or counts.empty:
            return None
        return {
            "title": title,
            "labels": counts.index.astype(str).tolist(),
            "values": counts.astype(float).tolist(),
        }

    def _chart_from_df(self, df: pd.DataFrame, label_col: str, value_col: str, title: str) -> Dict[str, Any]:
        if df is None or df.empty:
            return None
        return {
            "title": title,
            "labels": df[label_col].astype(str).tolist(),
            "values": pd.to_numeric(df[value_col], errors="coerce").fillna(0).astype(float).tolist(),
        }

    def _top_group_duration(
        self,
        group_col: Optional[str],
        top: bool = True,
        n: int = 5,
        min_count: int = 10,
    ) -> pd.DataFrame:
        dcol = self._duration_col()
        if not group_col or not dcol or group_col not in self.df.columns:
            return pd.DataFrame(columns=[group_col or "group", "count", "mean", "median", "max"])

        temp = self.df[[group_col, dcol]].copy().dropna(subset=[group_col, dcol])
        if temp.empty:
            return pd.DataFrame(columns=[group_col, "count", "mean", "median", "max"])

        temp[group_col] = temp[group_col].astype(str)
        temp[dcol] = pd.to_numeric(temp[dcol], errors="coerce")
        temp = temp.dropna(subset=[dcol])

        grp = temp.groupby(group_col)[dcol].agg(["count", "mean", "median", "max"]).reset_index()
        grp = grp[grp["count"] >= min_count]
        if grp.empty:
            return grp

        grp = grp.sort_values("mean", ascending=not top).head(n)
        return grp

    # -------------------------
    # Core summaries
    # -------------------------

    def overall_summary(self) -> Dict[str, Any]:
        rows = int(len(self.df))
        cols = int(len(self.df.columns))
        missing = int(self.df.isna().sum().sum())
        dups = int(self.df.duplicated().sum())

        sev_col = self._find_col("Severity")
        region_col = self._district_col()
        service_col = self._find_col("Service Type")
        rc_col = self._find_col("Primary Root Cause")
        dcol = self._duration_col()

        parts = [f"Dataset has {rows} rows, {cols} columns, {missing} missing cells, and {dups} duplicate rows."]
        highlights = [
            f"Rows: {rows}",
            f"Columns: {cols}",
            f"Missing cells: {missing}",
            f"Duplicate rows: {dups}",
        ]

        if sev_col:
            vc = self.df[sev_col].dropna().astype(str).value_counts()
            if not vc.empty:
                parts.append(f"Most common severity is '{vc.index[0]}' with {int(vc.iloc[0])} records.")
                highlights.append(f"Top severity: {vc.index[0]}")

        if region_col:
            vc = self.df[region_col].dropna().astype(str).value_counts()
            if not vc.empty:
                parts.append(f"Most affected region is '{vc.index[0]}' with {int(vc.iloc[0])} records.")
                highlights.append(f"Top region: {vc.index[0]}")

        if service_col:
            vc = self.df[service_col].dropna().astype(str).value_counts()
            if not vc.empty:
                parts.append(f"Most common service type is '{vc.index[0]}' with {int(vc.iloc[0])} records.")
                highlights.append(f"Top service: {vc.index[0]}")

        if rc_col:
            vc = self.df[rc_col].dropna().astype(str).value_counts()
            if not vc.empty:
                parts.append(f"Most frequent primary root cause is '{vc.index[0]}' with {int(vc.iloc[0])} records.")
                highlights.append(f"Top root cause: {vc.index[0]}")

        if dcol:
            s = pd.to_numeric(self.df[dcol], errors="coerce").dropna()
            if not s.empty:
                parts.append(
                    f"Average downtime is {round(float(s.mean()), 3)} hours, "
                    f"median is {round(float(s.median()), 3)} hours, and max is {round(float(s.max()), 3)} hours."
                )
                highlights.append(f"Avg downtime: {round(float(s.mean()), 3)} hrs")

        chart = None
        if sev_col:
            sev = self.df[sev_col].dropna().astype(str).value_counts().head(8)
            chart = self._chart_from_counts(sev, "Severity distribution")

        table = []
        if rc_col:
            rc = self.df[rc_col].dropna().astype(str).value_counts().head(10)
            table = pd.DataFrame({"value": rc.index, "count": rc.values}).to_dict(orient="records")

        return self._bundle(" ".join(parts), highlights=highlights, table=table, chart=chart)

    def root_cause_summary(self, layer_no: Optional[int] = None) -> Dict[str, Any]:
        candidates: List[str]

        if layer_no in {1, 2, 3}:
            candidates = [
                f"Root Cause(Layer {layer_no})",
                f"Fault Layer {layer_no}",
                f"Root Cause Layer {layer_no} (1st TT)",
                "Primary Root Cause",
            ]
        else:
            candidates = [
                "Primary Root Cause",
                "Root Cause(Layer 1)",
                "Root Cause(Layer 2)",
                "Root Cause(Layer 3)",
            ]

        for col in candidates:
            real = self._find_col(col)
            if not real:
                continue

            vc = self.df[real].dropna().astype(str).value_counts().head(10)
            if vc.empty:
                continue

            df = pd.DataFrame({"value": vc.index, "count": vc.values})
            answer = f"Most frequent value in '{real}' is '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
            highlights = [f"Top {real}: {df.iloc[0]['value']}"]
            chart = self._chart_from_df(df, "value", "count", f"{real} distribution")
            return self._bundle(answer, highlights=highlights, table=json_safe_records(df), chart=chart)

        return self._bundle("Root cause data is not available.", ok=False)

    def region_summary(self) -> Dict[str, Any]:
        col = self._district_col()
        if not col:
            return self._bundle("Region data is not available.", ok=False)

        vc = self.df[col].dropna().astype(str).value_counts().head(10)
        if vc.empty:
            return self._bundle("Region data is empty.", ok=False)

        df = pd.DataFrame({"value": vc.index, "count": vc.values})
        answer = f"Top region is '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
        highlights = [f"Top region: {df.iloc[0]['value']}"]
        chart = self._chart_from_df(df, "value", "count", f"{col} distribution")
        return self._bundle(answer, highlights=highlights, table=json_safe_records(df), chart=chart)

    def service_summary(self) -> Dict[str, Any]:
        col = self._find_col("Service Type")
        if not col:
            return self._bundle("Service type data is not available.", ok=False)

        vc = self.df[col].dropna().astype(str).value_counts().head(10)
        if vc.empty:
            return self._bundle("Service type data is empty.", ok=False)

        df = pd.DataFrame({"value": vc.index, "count": vc.values})
        answer = f"Most common service type is '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
        highlights = [f"Top service: {df.iloc[0]['value']}"]
        chart = self._chart_from_df(df, "value", "count", f"{col} distribution")
        return self._bundle(answer, highlights=highlights, table=json_safe_records(df), chart=chart)

    def client_summary(self) -> Dict[str, Any]:
        for col in ["Client Name", "Client Type", "Client Type NOC"]:
            real = self._find_col(col)
            if real:
                vc = self.df[real].dropna().astype(str).value_counts().head(10)
                if not vc.empty:
                    df = pd.DataFrame({"value": vc.index, "count": vc.values})
                    answer = f"Top value in '{real}' is '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
                    highlights = [f"Top {real}: {df.iloc[0]['value']}"]
                    chart = self._chart_from_df(df, "value", "count", f"{real} distribution")
                    return self._bundle(answer, highlights=highlights, table=json_safe_records(df), chart=chart)

        return self._bundle("Client data is not available.", ok=False)

    def duration_summary(self) -> Dict[str, Any]:
        dcol = self._duration_col()
        if not dcol:
            return self._bundle("Duration data is not available.", ok=False)

        s = pd.to_numeric(self.df[dcol], errors="coerce").dropna()
        if s.empty:
            return self._bundle("Duration data is empty.", ok=False)

        answer = (
            f"Average {dcol} is {round(float(s.mean()), 3)} hours, "
            f"median is {round(float(s.median()), 3)} hours, "
            f"90th percentile is {round(float(s.quantile(0.90)), 3)} hours, "
            f"and maximum is {round(float(s.max()), 3)} hours."
        )
        highlights = [
            f"Average: {round(float(s.mean()), 3)} hrs",
            f"Median: {round(float(s.median()), 3)} hrs",
            f"Max: {round(float(s.max()), 3)} hrs",
        ]
        chart_df = pd.DataFrame({
            "value": ["Average", "Median", "90th percentile", "Maximum"],
            "count": [float(s.mean()), float(s.median()), float(s.quantile(0.90)), float(s.max())],
        })
        chart = self._chart_from_df(chart_df, "value", "count", "Duration stats")
        return self._bundle(answer, highlights=highlights, table=json_safe_records(chart_df), chart=chart)

    def status_summary(self) -> Dict[str, Any]:
        col = self._find_col("TT Status")
        if not col:
            return self._bundle("TT Status data not available.", ok=False)

        vc = self.df[col].dropna().astype(str).value_counts()
        if vc.empty:
            return self._bundle("TT Status data is empty.", ok=False)

        df = pd.DataFrame({"value": vc.index, "count": vc.values})
        answer = f"Most common TT Status is '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
        highlights = [f"Top status: {df.iloc[0]['value']}"]
        chart = self._chart_from_df(df.head(8), "value", "count", "Ticket status")
        return self._bundle(answer, highlights=highlights, table=json_safe_records(df.head(10)), chart=chart)

    def performance_summary(self) -> Dict[str, Any]:
        parts: List[str] = []
        highlights: List[str] = []
        table_rows: List[Dict[str, Any]] = []
        chart = None

        status_col = self._find_col("TT Status")
        if status_col:
            vc = self.df[status_col].dropna().astype(str).value_counts()
            if not vc.empty:
                parts.append(f"Most common TT Status is '{vc.index[0]}' with {int(vc.iloc[0])} records.")
                highlights.append(f"Top status: {vc.index[0]}")
                status_df = pd.DataFrame({"value": vc.index[:8], "count": vc.values[:8]})
                chart = self._chart_from_df(status_df, "value", "count", "Ticket status")

        team_col = self._find_col("Team Attended")
        dcol = self._duration_col()
        if team_col and dcol:
            grp = self._top_group_duration(team_col, top=True, n=5, min_count=5)
            if not grp.empty:
                first = grp.iloc[0]
                parts.append(f"The slowest team bucket is '{first[team_col]}' with average {round(float(first['mean']), 3)} hours.")
                highlights.append(f"Slowest team bucket: {first[team_col]}")
                table_rows = json_safe_records(grp)

        if dcol:
            s = pd.to_numeric(self.df[dcol], errors="coerce").dropna()
            if not s.empty:
                parts.append(f"Overall average downtime is {round(float(s.mean()), 3)} hours with median {round(float(s.median()), 3)} hours.")
                highlights.append(f"Overall avg downtime: {round(float(s.mean()), 3)} hrs")

        return self._bundle(
            " ".join(parts) if parts else "Performance data is not available.",
            highlights=highlights,
            table=table_rows,
            chart=chart,
        )

    def trend_summary(self) -> Dict[str, Any]:
        tcol = self._main_time_col()
        if not tcol:
            return self._bundle("Time trend data is not available.", ok=False)

        s = self.df[tcol].dropna()
        if s.empty:
            return self._bundle("Time trend data is empty.", ok=False)

        daily = s.dt.date.value_counts().sort_index()
        hourly = s.dt.hour.value_counts().sort_index()
        weekday = s.dt.day_name().value_counts()
        monthly = s.dt.to_period("M").astype(str).value_counts().sort_index()

        answer = (
            f"Trend is based on '{tcol}'. "
            f"Peak day is {daily.idxmax()} with {int(daily.max())} incidents. "
            f"Peak hour is around {int(hourly.idxmax())}:00 with {int(hourly.max())} incidents. "
            f"Peak weekday is {weekday.idxmax()} with {int(weekday.max())} incidents. "
            f"Peak month is {monthly.idxmax()} with {int(monthly.max())} incidents."
        )
        highlights = [
            f"Peak day: {daily.idxmax()}",
            f"Peak hour: {int(hourly.idxmax())}:00",
            f"Peak weekday: {weekday.idxmax()}",
        ]
        chart_df = s.dt.hour.value_counts().sort_index().reset_index()
        chart_df.columns = ["value", "count"]
        chart = self._chart_from_df(chart_df, "value", "count", "Incidents by hour")
        return self._bundle(answer, highlights=highlights, table=json_safe_records(chart_df.head(24)), chart=chart)

    def future_risk_summary(self) -> Dict[str, Any]:
        dcol = self._duration_col()
        if not dcol:
            return self._bundle("Future risk analysis needs duration data.", ok=False)

        duration = pd.to_numeric(self.df[dcol], errors="coerce")
        candidates = [
            c for c in [
                "Primary Root Cause", "Root Cause(Layer 1)", "Root Cause(Layer 2)", "Root Cause(Layer 3)",
                "Fault Layer 1", "Fault Layer 2", "Fault Layer 3", "From Region", "To Region",
                "Service Type", "Client Name", "Client Type", "Team Attended", "Primary Root Cause Dept"
            ]
            if self._find_col(c)
        ]

        parts = ["Likely future risk areas are the categories that repeat often and also take longer to restore."]
        highlights: List[str] = []
        table_rows: List[Dict[str, Any]] = []

        for c in candidates[:4]:
            real = self._find_col(c)
            if not real:
                continue

            temp = pd.DataFrame({"cat": self.df[real], "dur": duration}).dropna(subset=["cat", "dur"])
            if temp.empty:
                continue

            grp = temp.groupby("cat")["dur"].agg(["count", "mean", "median", "max"]).reset_index()
            grp = grp[grp["count"] >= 10]
            if grp.empty:
                continue

            grp["risk_score"] = grp["count"] * grp["mean"]
            grp = grp.sort_values("risk_score", ascending=False).head(1)
            row = grp.iloc[0]

            parts.append(
                f"Top risk in '{real}' is '{row['cat']}' with {int(row['count'])} records and average duration {round(float(row['mean']), 3)} hours."
            )
            highlights.append(f"{real}: {row['cat']}")
            table_rows.append({
                "field": real,
                "value": row["cat"],
                "count": int(row["count"]),
                "avg_hours": round(float(row["mean"]), 3),
            })

        fr = self._find_col("From Region")
        prc = self._find_col("Primary Root Cause")
        if fr and prc:
            temp = self.df[[fr, prc]].copy()
            temp["dur"] = duration
            temp = temp.dropna(subset=[fr, prc, "dur"])
            if not temp.empty:
                grp = temp.groupby([fr, prc])["dur"].agg(["count", "mean"]).reset_index()
                grp = grp[grp["count"] >= 5]
                if not grp.empty:
                    grp["risk_score"] = grp["count"] * grp["mean"]
                    row = grp.sort_values("risk_score", ascending=False).iloc[0]
                    parts.append(
                        f"Most important combined risk area is region '{row[fr]}' with root cause '{row[prc]}' "
                        f"(count {int(row['count'])}, avg {round(float(row['mean']), 3)} hours)."
                    )
                    highlights.append(f"Hotspot: {row[fr]} + {row[prc]}")

        chart = None
        if table_rows:
            df_chart = pd.DataFrame(table_rows)
            chart = {
                "title": "Future risk areas",
                "labels": df_chart["value"].astype(str).tolist(),
                "values": pd.to_numeric(df_chart["avg_hours"], errors="coerce").fillna(0).astype(float).tolist(),
            }

        return self._bundle(" ".join(parts), highlights=highlights, table=table_rows, chart=chart)

    def improvement_summary(self) -> Dict[str, Any]:
        parts: List[str] = []
        highlights: List[str] = []
        table_rows: List[Dict[str, Any]] = []
        chart = None

        dcol = self._duration_col()
        region_col = self._district_col()

        # Weak regions by average downtime
        if region_col and dcol:
            weak_regions = self._top_group_duration(region_col, top=True, n=5, min_count=10)
            if not weak_regions.empty:
                first = weak_regions.iloc[0]
                parts.append(
                    f"Weakest regions by average downtime are {', '.join([str(x) for x in weak_regions[region_col].astype(str).tolist()])}."
                )
                highlights.append(f"Weakest region: {first[region_col]}")
                table_rows = json_safe_records(weak_regions)
                chart = {
                    "title": "Weak regions",
                    "labels": weak_regions[region_col].astype(str).tolist(),
                    "values": pd.to_numeric(weak_regions["mean"], errors="coerce").fillna(0).astype(float).tolist(),
                }

        # High duration outliers
        if dcol:
            s = pd.to_numeric(self.df[dcol], errors="coerce").dropna()
            if not s.empty:
                p90 = s.quantile(0.90)
                high_cnt = int((s > p90).sum())
                parts.append(f"There are {high_cnt} high-duration cases above the 90th percentile.")
                highlights.append(f"High-duration cases: {high_cnt}")

        # Repeat region + root cause hotspot
        fr = self._find_col("From Region")
        prc = self._find_col("Primary Root Cause")
        if fr and prc:
            temp = self.df[[fr, prc]].dropna()
            if not temp.empty:
                grp = (
                    temp.groupby([fr, prc])
                    .size()
                    .reset_index(name="count")
                    .sort_values("count", ascending=False)
                    .head(10)
                )
                if not grp.empty:
                    row = grp.iloc[0]
                    parts.append(
                        f"Preventive action should focus on region '{row[fr]}' and root cause '{row[prc]}' because they repeat often."
                    )
                    highlights.append(f"Focus: {row[fr]} + {row[prc]}")
                    if not table_rows:
                        table_rows = json_safe_records(grp)

        # Slow response buckets
        slow_cols = [
            self._find_col(c)
            for c in ["TNOC", "T Operations", "T Power", "TIPOM", "TSDHWDM", "TCCP", "TPARK", "TACCESS", "FFT from Third Party"]
        ]
        slow_cols = [c for c in slow_cols if c]
        slow_stats = []
        for c in slow_cols:
            s = pd.to_numeric(self.df[c], errors="coerce").dropna()
            if not s.empty and len(s) >= 5:
                slow_stats.append((c, float(s.mean()), int(s.count())))
        if slow_stats:
            slow_stats.sort(key=lambda x: x[1], reverse=True)
            top3 = slow_stats[:3]
            parts.append(
                "Slowest response buckets are "
                + ", ".join([f"'{c}' (avg {round(m, 3)} hrs, n={n})" for c, m, n in top3])
                + "."
            )
            highlights.extend([c for c, _, _ in top3])
            if chart is None:
                chart = {
                    "title": "Slow response buckets",
                    "labels": [c for c, _, _ in slow_stats[:5]],
                    "values": [m for _, m, _ in slow_stats[:5]],
                }

        return self._bundle(" ".join(parts) if parts else "No improvement insight available.", highlights=highlights, table=table_rows, chart=chart)

    # -------------------------
    # Compare logic
    # -------------------------

    def _region_compare_grouping(self, question: str, frame: pd.DataFrame) -> pd.DataFrame:
        """
        For region queries:
        - If question mentions city/prefix tokens like 'dhaka' and 'khulna',
          collapse matching region values to the first token (Dhaka, Khulna).
        - Otherwise compare exact region labels.
        """
        if frame.empty:
            return frame

        q_tokens = set(self._tokenize(question))
        labels = frame["group"].dropna().astype(str).unique().tolist()

        # prefix tokens like dhaka, khulna, chattogram
        prefix_hits = []
        for label in labels:
            ft = self._first_token(label)
            if ft and ft in q_tokens:
                prefix_hits.append(ft)

        prefix_hits = sorted(set(prefix_hits))

        if len(prefix_hits) >= 2:
            tmp = frame.copy()
            tmp["group"] = tmp["group"].astype(str).map(lambda x: self._first_token(x).title())
            tmp = tmp[tmp["group"].str.lower().isin(prefix_hits)]
            return tmp

        # exact label matches as fallback
        exact = self._rank_labels(question, labels, top_n=5, min_score=0.35)
        if exact:
            tmp = frame[frame["group"].isin(exact)].copy()
            if not tmp.empty:
                return tmp

        return frame

    def compare_summary(self, question: str, dimension: str) -> Dict[str, Any]:
        metric = self._metric_from_question(question)
        dim = (dimension or "").lower().strip()

        if dim == "region":
            frame = self._region_long_frame()
            if frame.empty:
                return self._bundle("Region comparison data is not available.", ok=False)
            frame = self._region_compare_grouping(question, frame)
            if frame.empty:
                return self._bundle("No usable region comparison data found.", ok=False)

        elif dim == "client":
            col = self._find_col("Client Name")
            frame = self._simple_group_frame(col)
            if frame.empty:
                return self._bundle("Client comparison data is not available.", ok=False)

        elif dim == "service":
            col = self._find_col("Service Type")
            frame = self._simple_group_frame(col)
            if frame.empty:
                return self._bundle("Service comparison data is not available.", ok=False)

        elif dim == "team":
            col = self._find_col("Team Attended")
            frame = self._simple_group_frame(col)
            if frame.empty:
                return self._bundle("Team comparison data is not available.", ok=False)

        else:
            return self.overall_summary()

        # Choose exact labels for non-region dimensions if explicitly mentioned
        if dim != "region":
            labels = frame["group"].dropna().astype(str).unique().tolist()
            exact = self._rank_labels(question, labels, top_n=5, min_score=0.35)
            if len(exact) >= 2:
                frame = frame[frame["group"].isin(exact)].copy()

        grp = self._aggregate_compare_frame(frame, metric)
        if grp.empty:
            # fallback to top groups on the chosen dimension
            if metric == "critical_count":
                # if no critical incidents, fall back to overall counts
                grp = frame.groupby("group").size().reset_index(name="incident_count").sort_values("incident_count", ascending=False).head(8)
                metric = "count"
            else:
                # for duration/count
                if "duration" in frame.columns:
                    grp = frame.groupby("group")["duration"].agg(["count", "mean", "median", "max"]).reset_index().sort_values("mean", ascending=False).head(8)

        if grp.empty:
            return self._bundle("No comparison data available for the selected question.", ok=False)

        # Answer text
        top_row = grp.iloc[0]
        groups_str = ", ".join(grp["group"].astype(str).head(5).tolist())

        if metric == "critical_count":
            answer = f"Compared critical incidents for {groups_str}. Highest critical count is '{top_row['group']}' with {int(top_row['critical_count'])} records."
            highlights = [f"Top critical group: {top_row['group']}", f"Critical count: {int(top_row['critical_count'])}"]
        elif metric == "count":
            answer = f"Compared incident counts for {groups_str}. Highest count is '{top_row['group']}' with {int(top_row['incident_count'])} records."
            highlights = [f"Top group: {top_row['group']}", f"Incident count: {int(top_row['incident_count'])}"]
        else:
            answer = f"Compared average downtime for {groups_str}. Highest average downtime is '{top_row['group']}' at {round(float(top_row['mean']), 3)} hours."
            highlights = [f"Top group: {top_row['group']}", f"Average downtime: {round(float(top_row['mean']), 3)} hrs"]

        chart = self._compare_chart(grp, metric)
        table = json_safe_records(grp.head(10))
        return self._bundle(answer, highlights=highlights, table=table, chart=chart)

    # -------------------------
    # Region / client / service grouped frames
    # -------------------------

    def _simple_group_frame(self, col: Optional[str]) -> pd.DataFrame:
        dcol = self._duration_col()
        if not col or not dcol or col not in self.df.columns:
            return pd.DataFrame(columns=["group", "duration", "severity", "ticket_id"])

        sev_col = self._find_col("Severity")
        tt_col = self._tt_col()
        use_cols = [col, dcol]
        if sev_col:
            use_cols.append(sev_col)
        if tt_col:
            use_cols.append(tt_col)

        tmp = self.df[use_cols].copy()
        rename_map = {col: "group", dcol: "duration"}
        if sev_col:
            rename_map[sev_col] = "severity"
        if tt_col:
            rename_map[tt_col] = "ticket_id"
        tmp = tmp.rename(columns=rename_map)

        tmp["group"] = tmp["group"].astype(str)
        tmp["duration"] = pd.to_numeric(tmp["duration"], errors="coerce")
        tmp = tmp.dropna(subset=["group", "duration"])

        if "ticket_id" in tmp.columns:
            tmp = tmp.drop_duplicates(subset=["ticket_id", "group"])
        else:
            tmp = tmp.drop_duplicates(subset=["group", "duration"])

        return tmp

    # -------------------------
    # Status helper
    # -------------------------

    def status_specific(self, q: str) -> Optional[str]:
        col = self._find_col("TT Status")
        if not col:
            return None
        vc = self.df[col].dropna().astype(str).value_counts()
        if vc.empty:
            return None
        q = q.lower()
        if "open" in q and "closed" not in q:
            open_like = vc[vc.index.str.contains("open", case=False, na=False)]
            if not open_like.empty:
                return "Open tickets: " + ", ".join([f"{idx} ({int(val)})" for idx, val in open_like.items()])
        if "closed" in q:
            closed_like = vc[vc.index.str.contains("closed", case=False, na=False)]
            if not closed_like.empty:
                return "Closed tickets: " + ", ".join([f"{idx} ({int(val)})" for idx, val in closed_like.items()])
        return None

    # -------------------------
    # Root layer helper
    # -------------------------

    def _root_layer_summary(self, layer_no: int) -> Dict[str, Any]:
        mapping = {
            1: ["Root Cause(Layer 1)", "Fault Layer 1", "Root Cause Layer 1 (1st TT)", "Primary Root Cause"],
            2: ["Root Cause(Layer 2)", "Fault Layer 2", "Root Cause Layer 2 (1st TT)", "Primary Root Cause"],
            3: ["Root Cause(Layer 3)", "Fault Layer 3", "Root Cause Layer 3 (1st TT)", "Primary Root Cause"],
        }
        for cand in mapping.get(layer_no, ["Primary Root Cause"]):
            real = self._find_col(cand)
            if not real:
                continue
            vc = self.df[real].dropna().astype(str).value_counts().head(10)
            if vc.empty:
                continue
            df = pd.DataFrame({"value": vc.index, "count": vc.values})
            answer = f"Most frequent value in '{real}' is '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
            highlights = [f"Top {real}: {df.iloc[0]['value']}"]
            chart = self._chart_from_df(df, "value", "count", f"{real} distribution")
            return self._bundle(answer, highlights=highlights, table=json_safe_records(df), chart=chart)

        return self._bundle(f"Layer {layer_no} root cause data is not available.", ok=False)

    # -------------------------
    # Main router
    # -------------------------

    def answer_question(self, question: str) -> Dict[str, Any]:
        q = safe_strip(question)
        if not q:
            return self._bundle("Please ask a question.", ok=False)

        intent, layer_no = self._detect_intent(q)
        q_low = q.lower()

        # Explicit compare intents
        if intent == "compare_region":
            return self.compare_summary(q, "region")
        if intent == "compare_client":
            return self.compare_summary(q, "client")
        if intent == "compare_service":
            return self.compare_summary(q, "service")
        if intent == "compare_team":
            return self.compare_summary(q, "team")

        # Improvement / risk
        if intent == "improvement":
            return self.improvement_summary()
        if intent == "risk":
            return self.future_risk_summary()

        # Root cause
        if intent == "root_cause_layer":
            if layer_no in {1, 2, 3}:
                return self._root_layer_summary(layer_no)
            return self._bundle("Please mention layer 1, layer 2, or layer 3 for root cause layer analysis.", ok=False)

        if intent == "root_cause_primary":
            return self.root_cause_summary()

        # Region / client / service
        if intent == "region":
            if "compare" in q_low:
                return self.compare_summary(q, "region")
            return self.region_summary()

        if intent == "client":
            if "compare" in q_low:
                return self.compare_summary(q, "client")
            return self.client_summary()

        if intent == "service":
            if "compare" in q_low:
                return self.compare_summary(q, "service")
            return self.service_summary()

        # Performance / status
        if intent == "performance":
            if "open" in q_low or "closed" in q_low:
                ans = self.status_specific(q_low)
                if ans:
                    return self._bundle(ans, highlights=[ans], table=[], chart=None)
            if "compare" in q_low and "team" in q_low:
                return self.compare_summary(q, "team")
            return self.performance_summary()

        # Trend
        if intent == "trend":
            if "cable" in q_low and "cut" in q_low:
                return self.cable_cut_region_summary()
            return self.trend_summary()

        # Summary / general explanation
        if any(x in q_low for x in ["overall summary", "summarize", "summary of the dataset", "provide an overall summary", "overview"]):
            return self.overall_summary()

        if any(x in q_low for x in ["simple language", "beginner", "simple words", "explain this data like i am a beginner"]):
            return self._bundle(
                "This is a telecom incident dataset. It shows where faults happen most, why they happen, and how long they take to fix.",
                highlights=["Telecom incident data", "Fault patterns", "Repair time"],
                table=[],
                chart=None,
            )

        # Time / duration questions
        if any(x in q_low for x in ["what is the average downtime", "what is the maximum downtime", "what is the minimum downtime", "average restoration duration"]):
            return self.duration_summary()

        if any(x in q_low for x in ["which hours have peak incident counts", "which fault occurs mostly during daytime", "which fault occurs mostly at night", "which days have the most incidents", "which months have the highest incidents"]):
            return self.trend_summary()

        if any(x in q_low for x in ["what problems are likely to happen again", "which root causes are likely to happen again", "predict possible future weak zones", "predict future network risk areas", "tell me the biggest risk in the network", "future risk"]):
            return self.future_risk_summary()

        if any(x in q_low for x in ["which zones need urgent improvement", "which areas are weak based on repeated incidents", "where should management focus first", "which regions require monitoring improvement", "suggest improvement areas", "which teams need performance improvement"]):
            return self.improvement_summary()

        if "cable cut" in q_low or "cable cuts" in q_low:
            return self.cable_cut_region_summary()

        if "open" in q_low or "closed" in q_low:
            ans = self.status_specific(q_low)
            if ans:
                return self._bundle(ans, highlights=[ans], table=[], chart=None)

        return self.overall_summary()

    # -------------------------
    # Misc helpers used above
    # -------------------------

    def cable_cut_region_summary(self) -> Dict[str, Any]:
        prc = self._find_col("Primary Root Cause")
        fr = self._find_col("From Region")
        tr = self._find_col("To Region")

        if not prc or (not fr and not tr):
            return self._bundle("Cable-cut region analysis not available.", ok=False)

        root = self.df[prc].astype(str).str.lower().fillna("")
        mask = root.str.contains("cable", na=False) | root.str.contains("cut", na=False)

        values = []
        for c in [fr, tr]:
            if c:
                values.extend(self.df.loc[mask, c].dropna().astype(str).tolist())

        if not values:
            return self._bundle("No cable-cut incidents found for region analysis.", ok=False)

        vc = pd.Series(values).value_counts()
        df = pd.DataFrame({"value": vc.index[:10], "count": vc.values[:10]})
        answer = f"Regions most affected by cable-cut incidents are led by '{df.iloc[0]['value']}' with {int(df.iloc[0]['count'])} records."
        highlights = [f"Top region: {df.iloc[0]['value']}"]
        chart = self._chart_from_df(df, "value", "count", "Cable cut regions")
        return self._bundle(answer, highlights=highlights, table=json_safe_records(df), chart=chart)