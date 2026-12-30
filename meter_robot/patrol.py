"""Multi-station patrol configuration schema, validation, reader factory, and batch runner.

Allows an autonomous inspection robot dog to define per-waypoint station profiles
(covering both the classic 6 meter classes and the 5 task-book device/state types:
indicator, switch/knife_switch, oil_level, rolling_digits, double_pointer) with
validated ROI crops, calibration parameters, alarm thresholds/states, and burst
or live video consensus settings.
"""
import json
import math
from pathlib import Path
import time
import warnings
from collections import Counter

import numpy as np

from .measurement_units import normalize_target
from .roi import parse_roi_bbox, validate_alignment
from .capture_quality import validate_quality_config
from .station_guard import validate_guard_config

SUPPORTED_ENGINES = (
    "auto",
    "components",
    "hybrid-digital",
    "lcd-decimal",
    "display-dot",
    "display-search",
    "display-auto",
    "industrial-led",
    "utm-level",
    "electrical-lite",
    "dial-thermometer",
    "indicator",
    "switch",
    "oil-level",
    "rolling-counter",
    "double-pointer",
)

SUPPORTED_KINDS = (
    "auto",
    "pointer",
    "digital",
    "linear",
    "indicator",
    "switch",
    "knife_switch",
    "oil_level",
    "rolling_digits",
    "double_pointer",
)

_ENGINE_DEFAULT_KIND = {
    "auto": "auto",
    "components": "auto",
    "display-dot": "digital",
    "display-search": "digital",
    "display-auto": "digital",
    "industrial-led": "digital",
    "lcd-decimal": "digital",
    "hybrid-digital": "digital",
    "utm-level": "linear",
    "electrical-lite": "pointer",
    "dial-thermometer": "pointer",
    "indicator": "indicator",
    "switch": "switch",
    "oil-level": "oil_level",
    "rolling-counter": "rolling_digits",
    "double-pointer": "double_pointer",
}


def default_kind_for_engine(engine):
    return _ENGINE_DEFAULT_KIND.get(engine, "auto")


def validate_station(raw, *, defaults=None):
    """Merge defaults into a station dict and validate all fields strictly."""
    if not isinstance(raw, dict):
        raise ValueError("Station entry must be a JSON object")
    cfg = dict(defaults or {})
    cfg.update(raw)

    sid = str(cfg.get("station_id") or "").strip()
    if not sid:
        raise ValueError("Station missing non-empty 'station_id'")
    cfg["station_id"] = sid
    cfg["asset_id"] = str(cfg.get("asset_id") or sid).strip()

    engine = str(cfg.get("engine") or "auto").strip()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Station '{sid}': unsupported engine '{engine}'")
    cfg["engine"] = engine

    kind = cfg.get("kind")
    if kind is None:
        kind = default_kind_for_engine(engine)
    else:
        kind = str(kind).strip()
        if kind not in SUPPORTED_KINDS:
            raise ValueError(f"Station '{sid}': unsupported kind '{kind}'")
    cfg["kind"] = kind

    if engine not in ("auto", "components") and kind != default_kind_for_engine(engine):
        if not (engine == "switch" and kind == "knife_switch"):
            raise ValueError(f"Station '{sid}': incompatible engine and kind")
    if engine == "switch" and kind == "knife_switch":
        cfg["switch_subtype"] = "knife_switch"

    if cfg.get("roi_bbox") is not None:
        cfg["roi_bbox"] = parse_roi_bbox(cfg["roi_bbox"])

    low = cfg.get("low")
    high = cfg.get("high")
    if low is not None:
        low = float(low)
        if not math.isfinite(low):
            raise ValueError(f"Station '{sid}': 'low' must be finite")
        cfg["low"] = low
    if high is not None:
        high = float(high)
        if not math.isfinite(high):
            raise ValueError(f"Station '{sid}': 'high' must be finite")
        cfg["high"] = high
    if low is not None and high is not None and low > high:
        raise ValueError(f"Station '{sid}': low ({low}) must be <= high ({high})")

    if cfg.get("alarm_states") is not None:
        if not isinstance(cfg["alarm_states"], list) or not all(isinstance(s, str) and s.strip() for s in cfg["alarm_states"]):
            raise ValueError(f"Station '{sid}': 'alarm_states' must be a list of non-empty strings")

    # Oil level thresholds
    if "oil_low_pct" in cfg or "oil_high_pct" in cfg:
        ol = float(cfg.get("oil_low_pct", 20.0))
        oh = float(cfg.get("oil_high_pct", 85.0))
        if not (0.0 <= ol < oh <= 100.0):
            raise ValueError(f"Station '{sid}': oil_low_pct ({ol}) and oil_high_pct ({oh}) must satisfy 0 <= low < high <= 100")
        cfg["oil_low_pct"] = ol
        cfg["oil_high_pct"] = oh

    # Rolling counter wheel counts
    if cfg.get("num_wheels") is not None:
        nw = cfg["num_wheels"]
        if type(nw) is not int or nw < 2 or nw > 12:
            raise ValueError(f"Station '{sid}': num_wheels must be in 2..12")
        cfg["num_wheels"] = nw
    if cfg.get("frac_wheels") is not None:
        fw = cfg["frac_wheels"]
        if type(fw) is not int or not 0 <= fw < (cfg.get("num_wheels") or 12):
            raise ValueError(f"Station '{sid}': invalid frac_wheels={fw}")
        cfg["frac_wheels"] = fw

    # Double pointer scale calibration: all-or-none
    cal_keys = ("scale_min_deg", "scale_max_deg", "scale_min_val", "scale_max_val")
    present_cal = [k for k in cal_keys if cfg.get(k) is not None]
    if present_cal and len(present_cal) != 4:
        raise ValueError(f"Station '{sid}': partial scale calibration {present_cal}; all 4 of {cal_keys} are required")
    for k in present_cal:
        val = float(cfg[k])
        if not math.isfinite(val):
            raise ValueError(f"Station '{sid}': {k} must be finite")
        cfg[k] = val

    # Confirm / burst / timeout settings
    if cfg.get("confirm_frames") is not None:
        cf = int(cfg["confirm_frames"])
        if cf < 1:
            raise ValueError(f"Station '{sid}': confirm_frames must be >= 1")
        cfg["confirm_frames"] = cf
    if cfg.get("burst_frames") is not None:
        bf = int(cfg["burst_frames"])
        if bf < 1:
            raise ValueError(f"Station '{sid}': burst_frames must be >= 1")
        cfg["burst_frames"] = bf
    if cfg.get("stale_timeout_s") is not None:
        st = float(cfg["stale_timeout_s"])
        if not math.isfinite(st) or st <= 0:
            raise ValueError(f"Station '{sid}': stale_timeout_s must be finite and positive")
        cfg["stale_timeout_s"] = st
    if cfg.get("time_budget_s") is not None:
        tb = float(cfg["time_budget_s"])
        if not math.isfinite(tb) or tb < 0:
            raise ValueError(f"Station '{sid}': time_budget_s must be finite and nonnegative")
        cfg["time_budget_s"] = tb
    if cfg.get("target_quantity") is not None:
        normalize_target(cfg["target_quantity"])
    if cfg.get("auto_scene") and (engine != "auto" or kind != "auto" or cfg.get("all_instruments")):
        raise ValueError("auto_scene requires automatic engine and kind without all_instruments")
    for field in ("defer_review", "auto_scene", "all_instruments", "enable_alarm", "burst_mode", "strict_transition"):
        if field in cfg and not isinstance(cfg[field], bool):
            raise ValueError(f"{field} must be a boolean")
    if cfg.get("defer_review") and not cfg.get("burst_mode"):
        raise ValueError("defer_review requires a bounded burst")
    return validate_guard_config(validate_quality_config(validate_alignment(cfg)))


def load_patrol_config(path):
    """Load and validate a multi-station patrol configuration JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("stations"), list) or not data["stations"]:
        raise ValueError("Patrol config must be a JSON object with a non-empty 'stations' list")
    defaults = data.get("defaults") if isinstance(data.get("defaults"), dict) else {}
    stations = []
    seen_ids = set()
    for raw in data["stations"]:
        st = validate_station(raw, defaults=defaults)
        if st.get("reference_image"):
            st["reference_image"] = str((Path(path).resolve().parent / st["reference_image"]).resolve())
        if st["station_id"] in seen_ids:
            raise ValueError(f"Duplicate station_id '{st['station_id']}' in patrol config")
        seen_ids.add(st["station_id"])
        stations.append(st)
    return {"patrol_name": data.get("patrol_name") or Path(path).stem, "defaults": defaults, "stations": stations}


def get_station(patrol_cfg, station_id):
    """Lookup a validated station config by station_id."""
    for st in patrol_cfg["stations"]:
        if st["station_id"] == station_id:
            return dict(st)
    avail = [s["station_id"] for s in patrol_cfg["stations"]]
    raise KeyError(f"Unknown station_id '{station_id}'. Available: {avail}")


def build_station_reader(cfg, *, gpu=False):
    """Instantiate the exact meter reader configured for a validated station."""
    engine = cfg.get("engine", "auto")
    target = normalize_target(cfg.get("target_quantity")) if cfg.get("target_quantity") is not None else None

    if engine == "auto":
        from .auto_reader import AutoMeterReader
        return AutoMeterReader(
            gpu=gpu,
            target_quantity=target,
            time_budget_s=cfg.get("time_budget_s"),
            use_vlm_unit=bool(cfg.get("use_vlm_unit", False)),
            all_instruments=bool(cfg.get("all_instruments", False)),
            auto_scene=bool(cfg.get("auto_scene", False)),
        )
    if engine == "indicator":
        from .indicator_light import IndicatorLightReader
        return IndicatorLightReader()
    if engine == "switch":
        from .switch_state import SwitchStateReader
        return SwitchStateReader(
            gpu=gpu,
            subtype=cfg.get("switch_subtype", "auto"),
            closed_angle_deg=float(cfg.get("closed_angle_deg", 45.0)),
        )
    if engine == "oil-level":
        from .oil_level import OilLevelReader
        return OilLevelReader(
            gpu=gpu,
            subtype=cfg.get("oil_subtype", "sight_glass"),
            low_pct=float(cfg.get("oil_low_pct", 20.0)),
            high_pct=float(cfg.get("oil_high_pct", 85.0)),
        )
    if engine == "rolling-counter":
        from .rolling_counter import RollingCounterReader
        return RollingCounterReader(
            gpu=gpu,
            num_wheels=cfg.get("num_wheels"),
            frac_wheels=cfg.get("frac_wheels"),
            strict_transition=bool(cfg.get("strict_transition", True)),
        )
    if engine == "double-pointer":
        from .double_pointer import DoublePointerReader
        return DoublePointerReader(
            primary_color=cfg.get("primary_color"),
            scale_min_deg=cfg.get("scale_min_deg"),
            scale_max_deg=cfg.get("scale_max_deg"),
            scale_min_val=cfg.get("scale_min_val"),
            scale_max_val=cfg.get("scale_max_val"),
            clockwise=bool(cfg.get("clockwise", True)),
            unit=cfg.get("unit"),
        )
    if engine == "utm-level":
        from .liquid_column import LiquidColumnReader
        return LiquidColumnReader(gpu=gpu)
    if engine == "electrical-lite":
        from .electrical_lite import ElectricalLiteReader
        return ElectricalLiteReader()
    if engine == "dial-thermometer":
        from .dial_temperature import DialTemperatureReader
        return DialTemperatureReader(gpu=gpu)
    if engine == "industrial-led":
        from .industrial_led import IndustrialReader
        return IndustrialReader(target_quantity=target)
    if engine == "display-auto":
        from .main_row import MainRowReader
        return MainRowReader()
    if engine == "display-search":
        from .display_search import DisplaySearchReader
        return DisplaySearchReader()
    if engine == "display-dot":
        from .display_dot import DisplayDotReader
        return DisplayDotReader()
    if engine == "lcd-decimal":
        from .decimal_reader import DecimalReader
        return DecimalReader()
    if engine == "hybrid-digital":
        from .hybrid_digital import HybridDigitalReader
        return HybridDigitalReader()
    if engine == "components":
        from .offline import OfflineReader
        return OfflineReader(gpu=gpu)
    raise ValueError(f"Unsupported engine '{engine}'")


def summarize_station_events(events_jsonl):
    """Parse a station's events.jsonl after run_video and extract confirmation, alarm, and latency stats."""
    rows = []
    for line in Path(events_jsonl).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    frames = [r for r in rows if r.get("event") == "frame"]
    latencies = [float(r["inference_ms"]) for r in frames if isinstance(r.get("inference_ms"), (int, float))]
    confirmed_frames = [r for r in frames if r.get("repeatable_reading") is not None]
    alarms_true = [r for r in frames if r.get("alarm") is True]
    alarms_false = [r for r in frames if r.get("alarm") is False]
    stale_frames = [r for r in frames if r.get("status") == "stale"]
    unreadable_frames = [r for r in frames if r.get("status") == "unreadable"]

    last_confirmed = confirmed_frames[-1] if confirmed_frames else None
    end = next((r for r in reversed(rows) if r.get("event") == "stream_end"), {})
    counts = Counter(r.get("decision", "unknown") for r in frames)
    return {
        "decision_counts": dict(counts),
        "end_reason": end.get("reason"),
        "review_job": end.get("review_job"),
        "first_confirmed_ms": confirmed_frames[0].get("visit_ms") if confirmed_frames else None,
        "frames_processed": len(frames),
        "confirmed_count": len(confirmed_frames),
        "first_confirmed_frame": confirmed_frames[0]["frame"] if confirmed_frames else None,
        "confirmed": last_confirmed is not None,
        "final_reading": last_confirmed.get("repeatable_reading") if last_confirmed else None,
        "final_alarm": last_confirmed.get("alarm") if last_confirmed else None,
        "final_threshold_status": (last_confirmed.get("threshold_check") or {}).get("status") if last_confirmed else None,
        "alarm_true_frames": len(alarms_true),
        "alarm_false_frames": len(alarms_false),
        "stale_frames": len(stale_frames),
        "unreadable_frames": len(unreadable_frames),
        "mean_inference_ms": round(float(np.mean(latencies)), 1) if latencies else None,
        "p95_inference_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        "max_inference_ms": round(float(np.max(latencies)), 1) if latencies else None,
    }


def run_station_video(station_cfg, video_source, out_dir, *, reader=None, gpu=False):
    """Execute one patrol station against a video clip or camera stream and return structured summary."""
    from .video import run_video

    st_out = Path(out_dir) / station_cfg["station_id"]
    st_out.mkdir(parents=True, exist_ok=True)
    events_path = st_out / "events.jsonl"
    if events_path.exists():
        events_path.unlink()

    rdr = reader if reader is not None else build_station_reader(station_cfg, gpu=gpu)
    kind_arg = station_cfg["kind"] if station_cfg["engine"] in ("auto", "components", "switch") else None
    t0 = time.perf_counter()
    run_video(str(video_source), rdr, st_out, station_cfg, kind=kind_arg)
    wall_s = time.perf_counter() - t0
    summary = summarize_station_events(events_path)
    summary.update(
        station_id=station_cfg["station_id"],
        asset_id=station_cfg["asset_id"],
        engine=station_cfg["engine"],
        kind=station_cfg["kind"],
        video_source=str(video_source),
        wall_s=round(wall_s, 3),
        annotated_exists=(st_out / "annotated.jpg").is_file(),
    )
    return summary


def _station_cache_key(st):
    return (
        st["engine"],
        st.get("switch_subtype"),
        st.get("closed_angle_deg"),
        st.get("oil_subtype"),
        st.get("oil_low_pct"),
        st.get("oil_high_pct"),
        st.get("num_wheels"),
        st.get("frac_wheels"),
        st.get("strict_transition"),
        st.get("primary_color"),
        st.get("scale_min_deg"),
        st.get("scale_max_deg"),
        st.get("scale_min_val"),
        st.get("scale_max_val"),
        st.get("clockwise"),
        st.get("unit") if st["engine"] == "double-pointer" else None,
        normalize_target(st.get("target_quantity")),
        st.get("time_budget_s") if st["engine"] == "auto" else None,
        bool(st.get("auto_scene")),
        bool(st.get("all_instruments")),
        bool(st.get("use_vlm_unit")),
        st.get("kind") if st["engine"] == "auto" else None,
    )


def warmup_reader(reader, cfg):
    if hasattr(reader, "warmup"):
        try:
            kind = cfg.get("kind")
            if cfg.get("engine") == "auto" and kind in ("digital", "pointer", "linear"):
                reader.warmup(kinds=(kind,))
            else:
                reader.warmup()
        except Exception as exc:
            warnings.warn(f"Reader warmup failed: {exc}", RuntimeWarning)


class PatrolEnginePool:
    """Persistent warmed-up reader pool for autonomous robot-dog patrol loops.

    Preloads and warms each unique engine configuration once at mission start so
    waypoint transitions avoid cold-start weight loading and CUDA kernel compilation.
    """

    def __init__(self, *, gpu=False, readers=None):
        self.gpu = bool(gpu)
        self.readers = {} if readers is None else readers

    def get(self, station_cfg):
        key = (self.gpu, _station_cache_key(station_cfg))
        rdr = self.readers.get(key)
        if rdr is None:
            rdr = build_station_reader(station_cfg, gpu=self.gpu)
            warmup_reader(rdr, station_cfg)
            self.readers[key] = rdr
        return rdr

    def preload(self, patrol_cfg):
        t0 = time.perf_counter()
        loaded = 0
        for st in patrol_cfg.get("stations", []):
            key = (self.gpu, _station_cache_key(st))
            if key not in self.readers:
                self.get(st)
                loaded += 1
        return {"loaded": loaded, "cached_engines": len(self.readers), "warmup_s": round(time.perf_counter() - t0, 3)}


def run_patrol_batch(patrol_cfg, source_map, out_dir, *, gpu=False, shared_readers=None):
    """Run all stations in patrol_cfg that have an entry in source_map and write patrol_summary.json."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    pool = PatrolEnginePool(gpu=gpu, readers=shared_readers)
    t0 = time.perf_counter()
    for st in patrol_cfg["stations"]:
        sid = st["station_id"]
        if sid not in source_map:
            continue
        rdr = pool.get(st)
        res = run_station_video(st, source_map[sid], out_root, reader=rdr, gpu=gpu)
        results.append(res)

    report = {
        "patrol_name": patrol_cfg.get("patrol_name"),
        "stations_run": len(results),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "results": results,
    }
    (out_root / "patrol_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
