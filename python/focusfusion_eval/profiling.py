"""Optional CoreML / on-device mobile systems profiling schema & comparison ingestion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


VALID_THERMAL_STATES = {"nominal", "fair", "serious", "critical", "unknown"}


@dataclass(frozen=True)
class CoreMLProfileRecord:
    """Validated device profiling entry for iPhone 13 Pro CoreML Mono-FM vs Classical DfF."""

    schema_version: str
    device_model: str
    method: str
    model_name: str
    input_width: int
    input_height: int
    median_latency_ms: float
    p95_latency_ms: float
    peak_ram_mb: float
    thermal_state: str
    compute_units: str = "ALL"
    runs: int = 1
    notes: str = ""
    timestamp_iso8601: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CoreMLProfileRecord":
        schema_ver = str(raw.get("schema_version", "1.0"))
        if schema_ver != "1.0":
            raise ValueError(f"Unsupported device profile schema_version {schema_ver!r}")

        for req in (
            "device_model",
            "method",
            "model_name",
            "input_width",
            "input_height",
            "median_latency_ms",
            "p95_latency_ms",
            "peak_ram_mb",
            "thermal_state",
        ):
            if req not in raw:
                raise ValueError(f"Missing required profile field {req!r}")

        input_w = int(raw["input_width"])
        input_h = int(raw["input_height"])
        med_ms = float(raw["median_latency_ms"])
        p95_ms = float(raw["p95_latency_ms"])
        peak_mb = float(raw["peak_ram_mb"])
        thermal = str(raw["thermal_state"]).strip().lower()

        if input_w <= 0 or input_h <= 0:
            raise ValueError(f"Invalid input dimensions {input_w}x{input_h}")
        if med_ms < 0.0 or p95_ms < 0.0 or peak_mb < 0.0:
            raise ValueError("Latency and peak RAM must be non-negative")
        if thermal not in VALID_THERMAL_STATES:
            raise ValueError(f"Invalid thermal_state {thermal!r}; expected one of {sorted(VALID_THERMAL_STATES)}")

        return cls(
            schema_version=schema_ver,
            device_model=str(raw["device_model"]),
            method=str(raw["method"]),
            model_name=str(raw["model_name"]),
            input_width=input_w,
            input_height=input_h,
            median_latency_ms=med_ms,
            p95_latency_ms=p95_ms,
            peak_ram_mb=peak_mb,
            thermal_state=thermal,
            compute_units=str(raw.get("compute_units", "ALL")),
            runs=int(raw.get("runs", 1)),
            notes=str(raw.get("notes", "")),
            timestamp_iso8601=str(raw.get("timestamp_iso8601", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "device_model": self.device_model,
            "method": self.method,
            "model_name": self.model_name,
            "input_width": self.input_width,
            "input_height": self.input_height,
            "median_latency_ms": self.median_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "peak_ram_mb": self.peak_ram_mb,
            "thermal_state": self.thermal_state,
            "compute_units": self.compute_units,
            "runs": self.runs,
            "notes": self.notes,
            "timestamp_iso8601": self.timestamp_iso8601,
        }


def load_device_profile_records(paths: Sequence[str | Path]) -> list[CoreMLProfileRecord]:
    """Load one or more JSON profile logs (single object, list, or `{"records": [...]}`)."""
    records: list[CoreMLProfileRecord] = []
    for p in paths:
        src = Path(p)
        raw = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict) and isinstance(raw.get("records"), list):
            items = raw["records"]
        elif isinstance(raw, dict):
            items = [raw]
        else:
            raise ValueError(f"Unsupported profile JSON structure in {src}")
        for item in items:
            records.append(CoreMLProfileRecord.from_dict(item))
    return records


def build_systems_comparison(
    records: Sequence[CoreMLProfileRecord],
    *,
    aggregate_rows: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Combine on-device latency/RAM/thermal logs with overall 2D/3D accuracy when available."""
    accuracy_by_method: dict[str, dict[str, Any]] = {}
    if aggregate_rows:
        for row in aggregate_rows:
            if row.get("stratum") == "conf_ge1_all" and row.get("tag_group") == "all":
                accuracy_by_method[str(row["method"])] = row

    comparison: list[dict[str, Any]] = []
    for rec in records:
        row = rec.to_dict()
        acc = accuracy_by_method.get(rec.method)
        if acc is not None:
            row["abs_rel_mean"] = acc.get("abs_rel_mean")
            row["rmse_mean"] = acc.get("rmse_mean")
            row["delta1_mean"] = acc.get("delta1_mean")
            row["chamfer_l1_m_mean"] = acc.get("chamfer_l1_m_mean")
        else:
            row["abs_rel_mean"] = None
            row["rmse_mean"] = None
            row["delta1_mean"] = None
            row["chamfer_l1_m_mean"] = None
        comparison.append(row)
    return comparison
