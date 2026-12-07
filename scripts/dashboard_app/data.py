"""Read study data folders for the dashboard JSON APIs."""

from __future__ import annotations

import csv
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, TypedDict

from .constants import JOBS, PROMPT_LABELS, STRATEGY_LABELS


class PFInfo(TypedDict):
    strat: str
    model: str | None
    prompt: str | None
    kind: str
    conf: bool


class ModelStats(TypedDict):
    calls: int
    valid: int
    invalid: int
    tok_in: float
    tok_out: float
    cost: float
    tok_total: float


class WeekSummary(TypedDict):
    week_id: str
    cutoff: str
    jobs: list[str]
    cost: float
    audit_ok: str | None
    backup: str | None
    attention: int
    failed_job: str
    fallback_rows: int
    llm_calls: int


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x: str | None) -> float:
    try:
        return float(x) if x not in (None, "") else 0.0
    except (ValueError, TypeError):
        return 0.0


def _truth(x: str | None) -> str | None:
    return x if x in ("True", "False") else None


def _parse_pf(name: str) -> PFInfo:
    p = name.split("__")
    strat = p[0] if p else name
    out: PFInfo = {
        "strat": strat,
        "model": None,
        "prompt": None,
        "kind": "steered",
        "conf": False,
    }
    if strat in ("HRP", "EW"):
        out["kind"] = "control"
    elif len(p) > 1 and p[1] == "Q0":
        out["kind"] = "q0"
    else:
        if len(p) > 1:
            out["model"] = p[1]
        if len(p) > 2:
            out["prompt"] = "__".join(p[2:])
        if out["model"] == "CONF" and len(p) > 3:
            out["conf"] = True
            out["model"] = p[2]
            out["prompt"] = "__".join(p[3:])
    return out


def _week_cutoff(week_id: str) -> str:
    """Friday of the ISO week (the data cutoff), e.g. 2026-W48 -> 2026-11-27."""
    try:
        y, w = week_id.split("-W")
        return date.fromisocalendar(int(y), int(w), 5).isoformat()
    except (ValueError, AttributeError):
        return ""


def _week_jobs(row: dict[str, str]) -> list[str]:
    return [row.get(f"{j}_state") or "" for j in JOBS]


def _week_has_weights(week_dir: Path) -> bool:
    lock = week_dir / "weights" / "locked.json"
    if lock.exists():
        return True
    wdir = week_dir / "weights"
    return wdir.is_dir() and any(wdir.glob("*.csv"))


def _is_week_id(name: str) -> bool:
    year, _, week = name.partition("-W")
    return len(year) == 4 and year.isdigit() and len(week) == 2 and week.isdigit()


def _jobs_from_disk(week_dir: Path) -> list[str] | None:
    """Job states from status files. None when the week has no job folder yet.

    The study log is written at the end of a run, so an in-progress week only
    exists as these files until then.
    """
    jdir = week_dir / "jobs"
    if not jdir.is_dir():
        return None
    states: list[str] = []
    found = False
    for job in JOBS:
        path = jdir / f"{job}.status.json"
        if not path.exists():
            states.append("")
            continue
        found = True
        try:
            states.append(json.loads(path.read_text(encoding="utf-8")).get("state") or "")
        except (OSError, json.JSONDecodeError):
            states.append("")
    return states if found else None


def _attention_count(summary_path: Path) -> int:
    if not summary_path.exists():
        return 0
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    if "## Needs attention" not in text:
        return 0
    return sum(
        1
        for line in text.split("## Needs attention", 1)[1].splitlines()
        if line.strip().startswith("-")
        and line.strip().lstrip("- ").strip().lower() not in ("nothing", "none", "n/a", "-")
    )


def _fallback_rows(week_dir: Path) -> int:
    return len(_read_csv(week_dir / "fallbacks.csv"))


def _week_llm_counts(week_dir: Path) -> tuple[int, int]:
    rows = _read_csv(week_dir / "llm_scores.csv")
    calls = len(rows)
    invalid = sum(1 for r in rows if r.get("valid") != "True")
    return calls, invalid


def _accounts_summary(root: Path) -> dict[str, Any]:
    """Aggregate stats across simulation accounts for the overview strip."""
    pdir = root / "portfolios"
    items: list[dict[str, Any]] = []
    if pdir.exists():
        for d in sorted(pdir.iterdir()):
            rows = _read_csv(d / "daily.csv")
            if not rows:
                continue
            vals = [_f(r.get("value")) for r in rows]
            first, last = vals[0], vals[-1]
            items.append(
                {
                    "name": d.name,
                    "value": last,
                    "ret": (last / first - 1.0) if first else 0.0,
                    "cost": _f(rows[-1].get("cumulative_cost")),
                }
            )
    if not items:
        return {"n": 0}
    best_v = max(items, key=lambda x: x["value"])
    worst_v = min(items, key=lambda x: x["value"])
    best_r = max(items, key=lambda x: x["ret"])
    worst_r = min(items, key=lambda x: x["ret"])
    return {
        "n": len(items),
        "avg_value": sum(i["value"] for i in items) / len(items),
        "avg_return": sum(i["ret"] for i in items) / len(items),
        "total_value": sum(i["value"] for i in items),
        "total_cost": sum(i["cost"] for i in items),
        "best_value": best_v,
        "worst_value": worst_v,
        "best_return": best_r,
        "worst_return": worst_r,
    }


_OPS_FIELDS = [
    "universe_size", "n_removed", "removed", "n_large_move", "n_market_cap_carried",
    "price_provider", "price_feed", "kronos_fallback", "kronos_peak_gpu_mb",
    "sources", "n_fallback_rows", "api_cost_usd", "litellm_cost_usd",
    "canary_matches", "model_versions", "model_change", "backup_verified",
    "arctic_gpu_hours_est", "arctic_gpu_hours_total", "arctic_gpu_hours_projected",
]


def book_payload(root: Path) -> dict[str, Any]:
    out_dir = root / "outputs"
    rows = _read_csv(out_dir / "study_log.csv")
    weeks: list[WeekSummary] = []
    model_stats: dict[tuple[str, str], ModelStats] = {}
    endpoints: dict[str, dict[str, Any]] = {}
    kpis: dict[str, float] = {
        "failed_jobs": 0,
        "llm_calls": 0,
        "invalid": 0,
        "cost_total": 0.0,
        "audit_fail": 0,
        "fallback_rows": 0,
        "portfolios": 0,
    }
    attention_all: list[str] = []
    for r in rows:
        week = r.get("week_id", "")
        week_dir = out_dir / week
        jobs = _jobs_from_disk(week_dir) or _week_jobs(r)
        kpis["failed_jobs"] += sum(1 for j in jobs if j == "failed")
        audit_ok = _truth(r.get("audit_ok"))
        if audit_ok == "False":
            kpis["audit_fail"] += 1
        cost = _f(r.get("api_cost_usd")) or _f(r.get("litellm_cost_usd"))
        kpis["cost_total"] += cost
        calls, invalid = _week_llm_counts(week_dir)
        kpis["llm_calls"] += calls
        kpis["invalid"] += invalid
        fb = _fallback_rows(week_dir)
        kpis["fallback_rows"] += fb
        att = _attention_count(week_dir / "run_summary.md")
        # attention lines for the overview feed
        sp = week_dir / "run_summary.md"
        if sp.exists():
            text = sp.read_text(encoding="utf-8", errors="replace")
            if "## Needs attention" in text:
                for ln in text.split("## Needs attention", 1)[1].splitlines():
                    ln = ln.strip()
                    if ln.startswith("-"):
                        attention_all.append(f"{week}: {ln.lstrip('- ').strip()}")
        # model health from llm_scores.csv
        for s in _read_csv(week_dir / "llm_scores.csv"):
            key = (s.get("model", "?"), s.get("config_id", "?"))
            st = model_stats.setdefault(
                key, {"calls": 0, "valid": 0, "invalid": 0, "tok_in": 0.0,
                      "tok_out": 0.0, "cost": 0.0, "tok_total": 0.0}
            )
            st["calls"] += 1
            ok = s.get("valid") == "True"
            st["valid" if ok else "invalid"] += 1
            ti, to = _f(s.get("tokens_in")), _f(s.get("tokens_out"))
            st["tok_in"] += ti
            st["tok_out"] += to
            st["tok_total"] += ti + to
            st["cost"] += _f(s.get("cost_usd"))
            ep = endpoints.setdefault(
                s.get("model", "?"),
                {
                    "model": s.get("model", "?"),
                    "provider": s.get("endpoint", "?"),
                    "endpoint": s.get("endpoint", "?"),
                    "version": s.get("model_version") or "",
                    "prompts": set(),
                },
            )
            if s.get("config_id"):
                ep["prompts"].add(s["config_id"])
        # portfolio count from the latest weights folder seen so far
        wdir = week_dir / "weights"
        n_pf = (
            len([p for p in wdir.glob("*.csv")]) if wdir.exists() else 0
        )
        if n_pf:
            kpis["portfolios"] = n_pf
        weeks.append(
            {
                "week_id": week,
                "cutoff": _week_cutoff(week),
                "jobs": jobs,
                "cost": cost,
                "audit_ok": audit_ok,
                "backup": _truth(r.get("backup_verified")),
                "attention": att,
                "failed_job": r.get("failed_job") or "",
                "fallback_rows": fb,
                "llm_calls": calls,
                "has_weights": _week_has_weights(week_dir),
            }
        )
    seen = {w["week_id"] for w in weeks}
    if out_dir.is_dir():
        for entry in sorted(out_dir.iterdir()):
            if not entry.is_dir() or not _is_week_id(entry.name) or entry.name in seen:
                continue
            jobs = _jobs_from_disk(entry)
            if jobs is None:
                continue
            calls, invalid = _week_llm_counts(entry)
            kpis["llm_calls"] += calls
            kpis["invalid"] += invalid
            kpis["failed_jobs"] += sum(1 for j in jobs if j == "failed")
            fb = _fallback_rows(entry)
            kpis["fallback_rows"] += fb
            weeks.append(
                {
                    "week_id": entry.name,
                    "cutoff": _week_cutoff(entry.name),
                    "jobs": jobs,
                    "cost": 0.0,
                    "audit_ok": None,
                    "backup": None,
                    "attention": _attention_count(entry / "run_summary.md"),
                    "failed_job": "",
                    "fallback_rows": fb,
                    "llm_calls": calls,
                    "has_weights": _week_has_weights(entry),
                }
            )
    weeks.sort(key=lambda w: w["week_id"])
    kpis["weeks"] = len(weeks)
    kpis["invalid_rate"] = kpis["invalid"] / kpis["llm_calls"] if kpis["llm_calls"] else 0.0
    model_detail = [
        {
            "model": m,
            "prompt": p,
            "calls": st["calls"],
            "valid": st["valid"],
            "invalid": st["invalid"],
            "valid_rate": st["valid"] / st["calls"] if st["calls"] else 0.0,
            "tok_in": int(st["tok_in"]),
            "tok_out": int(st["tok_out"]),
            "avg_tok": st["tok_total"] / st["calls"] if st["calls"] else 0,
            "cost": st["cost"],
        }
        for (m, p), st in sorted(model_stats.items())
    ]
    ep_list: list[dict[str, Any]] = []
    for e in endpoints.values():
        e["prompts"] = ", ".join(sorted(e["prompts"]))
        ep_list.append(e)
    # Live activity = jobs whose status file says "running" or "pending" on the newest
    # active week, merged with whatever progress.json last recorded. "pending" covers
    # J5 waiting on provider batches and jobs queued behind it. Stale progress entries
    # from finished jobs are ignored so the panel never shows ghosts.
    active: list[dict[str, Any]] = []
    live = False
    candidates: list[tuple[str, str, str, dict[str, Any]]] = []
    for w in weeks:
        jdir = out_dir / w["week_id"] / "jobs"
        if not jdir.exists():
            continue
        prog_path = out_dir / w["week_id"] / "progress.json"
        prog = (
            json.loads(prog_path.read_text(encoding="utf-8"))
            if prog_path.exists()
            else {}
        )
        for p in jdir.glob("*.status.json"):
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            state = st.get("state")
            if state not in ("running", "pending"):
                continue
            if state == "running":
                live = True
            job = st.get("job") or p.name.split(".")[0]
            # progress keys may be per-model ("J4 claude-...") - match exact or prefixed
            matches = {
                k: v for k, v in prog.items() if k == job or k.startswith(f"{job} ")
            }
            if matches:
                for pk, pv in sorted(matches.items()):
                    candidates.append((w["week_id"], pk, state, pv))
            else:
                candidates.append((w["week_id"], job, state, {}))
    if candidates:
        newest = max(c[0] for c in candidates)
        active = [
            {
                "week": wk,
                "job": job,
                "state": state,
                "done": pr.get("done"),
                "total": pr.get("total"),
                "elapsed_s": pr.get("elapsed_s"),
                "projected_finish": pr.get("projected_finish"),
                "stage": pr.get("stage"),
            }
            for wk, job, state, pr in candidates
            if wk == newest
        ]
    ops: dict[str, Any] = {}
    if rows:
        r = rows[-1]
        ops = {k: r.get(k) for k in _OPS_FIELDS}
        ops["week_id"] = r.get("week_id")
        ops["git_commit"] = (r.get("git_commit") or "")[:10]
        ops["audit_ok"] = r.get("audit_ok")
        ops["failed_job"] = r.get("failed_job") or ""
    with_weights = [w["week_id"] for w in weeks if w.get("has_weights")]
    return {
        "book": root.name,
        "data_dir": str(root),
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "latest_week": weeks[-1]["week_id"] if weeks else None,
        "default_portfolio_week": with_weights[-1] if with_weights else None,
        "live": live,
        "active": active,
        "kpis": kpis,
        "weeks": weeks,
        "models": model_detail,
        "model_detail": model_detail,
        "endpoints": ep_list,
        "attention": attention_all[-30:],
        "accounts": _accounts_summary(root),
        "ops": ops,
    }


def portfolios_payload(root: Path, week: str) -> dict[str, Any]:
    week_dir = root / "outputs" / week
    wdir = week_dir / "weights"
    # ticker -> name/sector from the week's snapshot reference or universe
    info: dict[str, dict[str, str]] = {}
    ref = _read_csv(root / "snapshots" / week / "reference.csv")
    for r in ref:
        info[r.get("ticker", "")] = {"name": r.get("name", ""), "sector": r.get("sector", "")}
    if not info:
        uni = _read_csv(root / "snapshots" / week / "universe.csv")
        for r in uni:
            info[r.get("ticker", "")] = {
                "name": r.get("name", ""),
                "sector": r.get("sector", ""),
            }
    portfolios: list[dict[str, Any]] = []
    if wdir.exists():
        for csv_path in sorted(wdir.glob("*.csv")):
            name = csv_path.stem
            meta: dict[str, Any] = {}
            mp = wdir / f"{name}.meta.json"
            if mp.exists():
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            rows = _read_csv(csv_path)
            holdings: list[dict[str, Any]] = [
                {
                    "ticker": r.get("ticker", ""),
                    "weight": _f(r.get("weight")),
                    "name": info.get(r.get("ticker", ""), {}).get("name", ""),
                    "sector": info.get(r.get("ticker", ""), {}).get("sector", ""),
                    "mu_bl": _f(r.get("mu_bl")) or None,
                    "tilt": _f(r.get("tilt")) or None,
                    "pi": _f(r.get("pi")) or None,
                    "z_b": _f(r.get("z_b")) or None,
                    "z_L": _f(r.get("z_L")) or None,
                }
                for r in rows
                if _f(r.get("weight")) > 0
            ]
            holdings.sort(key=lambda h: -h["weight"])
            pf = _parse_pf(name)
            portfolios.append(
                {
                    "name": name,
                    "kind": pf["kind"],
                    "conf": pf["conf"],
                    "n_positions": len(holdings),
                    "max_weight": max((h["weight"] for h in holdings), default=0.0),
                    "te_vs_q0": meta.get("expected_te_vs_q0"),
                    "view_shift": meta.get("view_shift"),
                    "ic_b": meta.get("ic_b"),
                    "solver": meta.get("solver"),
                    "fallback": bool(meta.get("fallback")),
                    "strategy_diag": meta.get("strategy_diagnostics") or {},
                    "holdings": holdings,
                }
            )
    return {"week": week, "portfolios": portfolios}


def portfolio_detail(root: Path, name: str, week: str | None = None) -> dict[str, Any]:
    # use the requested week, else the newest week containing this portfolio
    candidates = (
        [root / "outputs" / week]
        if week
        else sorted((root / "outputs").iterdir(), reverse=True)
    )
    for week_dir in candidates:
        if not week_dir.is_dir():
            continue
        p = week_dir / "weights" / f"{name}.csv"
        if not p.exists():
            continue
        payload = portfolios_payload(root, week_dir.name)
        for pf in payload["portfolios"]:
            if pf["name"] == name:
                return {"week": week_dir.name, "portfolio": pf}
    return {"week": None, "portfolio": None}


def _daily_rows(portfolio_id: str, root: Path) -> list[dict[str, str]]:
    return _read_csv(root / "portfolios" / portfolio_id / "daily.csv")


def _spark(values: list[float], w: int = 120, h: int = 36) -> str:
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    rng = (hi - lo) or 1.0
    step = max(1, len(values) // w)
    pts = values[::step]
    if pts[-1] != values[-1]:
        pts.append(values[-1])
    xy = " ".join(
        f"{i * (100 / max(len(pts) - 1, 1)):.1f},{h - (v - lo) / rng * (h - 4) - 2:.1f}"
        for i, v in enumerate(pts)
    )
    return (
        f'<svg viewBox="0 0 100 {h}" preserveAspectRatio="none" style="width:100%;height:{h}px">'
        f'<polyline points="{xy}" fill="none" stroke="var(--green)" stroke-width="1.5"/></svg>'
    )


def accounts_payload(root: Path) -> dict[str, Any]:
    pdir = root / "portfolios"
    out: list[dict[str, Any]] = []
    if pdir.exists():
        for d in sorted(pdir.iterdir()):
            daily_path = d / "daily.csv"
            if not daily_path.exists():
                continue
            rows = _read_csv(daily_path)
            if not rows:
                continue
            vals = [_f(r.get("value")) for r in rows]
            first, last = vals[0], vals[-1]
            ret = (last / first - 1.0) if first else 0.0
            ret_1d = (vals[-1] / vals[-2] - 1.0) if len(vals) > 1 and vals[-2] else 0.0
            ret_1w = (vals[-1] / vals[-6] - 1.0) if len(vals) > 6 and vals[-6] else 0.0
            trades = _read_csv(d / "trades.csv")
            out.append(
                {
                    "name": d.name,
                    "value": last,
                    "cash": _f(rows[-1].get("cash")),
                    "n_positions": _f(rows[-1].get("n_positions")),
                    "cumulative_cost": _f(rows[-1].get("cumulative_cost")),
                    "return": ret,
                    "ret_1d": ret_1d,
                    "ret_1w": ret_1w,
                    "first_date": rows[0].get("date", ""),
                    "last_date": rows[-1].get("date", ""),
                    "n_days": len(rows),
                    "n_trades": len(trades),
                    "spark": _spark(vals),
                }
            )
    out.sort(key=lambda a: -a["return"])
    return {"accounts": out}


def account_detail(root: Path, name: str) -> dict[str, Any]:
    if "/" in name or ".." in name:
        return {"error": "bad name"}
    import math
    import statistics

    d = root / "portfolios" / name
    daily = _read_csv(d / "daily.csv")
    trades = _read_csv(d / "trades.csv")
    # current holdings: net shares and cost basis from the full trade ledger,
    # last observed target weight from weight_after
    holds: dict[str, dict[str, float]] = {}
    for t in trades:
        tk = t.get("ticker", "")
        if not tk:
            continue
        h = holds.setdefault(tk, {"shares": 0.0, "cost": 0.0, "weight": 0.0})
        sh, val = _f(t.get("shares")), _f(t.get("trade_value"))
        sign = 1.0 if t.get("side") == "buy" else -1.0
        h["shares"] += sign * sh
        h["cost"] += sign * val
        w = _f(t.get("weight_after"))
        if w:
            h["weight"] = w
    # ticker names/sectors from the newest snapshot reference
    meta: dict[str, dict[str, str]] = {}
    snaps = root / "snapshots"
    if snaps.exists():
        refs = sorted(p for p in snaps.iterdir() if (p / "reference.csv").exists())
        if refs:
            for r in _read_csv(refs[-1] / "reference.csv"):
                meta[r.get("ticker", "")] = {
                    "name": r.get("name", ""),
                    "sector": r.get("sector", ""),
                }
    holdings: list[dict[str, Any]] = [
        {
            "ticker": tk,
            "name": meta.get(tk, {}).get("name", ""),
            "sector": meta.get(tk, {}).get("sector", ""),
            "shares": h["shares"],
            "cost": h["cost"],
            "weight": h["weight"],
        }
        for tk, h in holds.items()
        if abs(h["shares"]) > 1e-9
    ]
    holdings.sort(key=lambda x: -abs(x["weight"]))
    # performance stats from the daily ledger
    vals = [_f(r.get("value")) for r in daily if _f(r.get("value"))]
    stats: dict[str, Any] = {}
    if len(vals) > 1:
        rets = [vals[i] / vals[i - 1] - 1.0 for i in range(1, len(vals)) if vals[i - 1]]
        peak, mdd = vals[0], 0.0
        for v in vals:
            peak = max(peak, v)
            mdd = min(mdd, v / peak - 1.0)
        sd = statistics.stdev(rets) if len(rets) > 1 else 0.0
        stats = {
            "total_return": vals[-1] / vals[0] - 1.0 if vals[0] else 0.0,
            "ret_1d": rets[-1] if rets else 0.0,
            "ret_1w": (vals[-1] / vals[-6] - 1.0) if len(vals) > 6 and vals[-6] else 0.0,
            "best_day": max(rets) if rets else 0.0,
            "worst_day": min(rets) if rets else 0.0,
            "vol": sd * math.sqrt(252),
            "max_dd": mdd,
            "sharpe": (statistics.mean(rets) / sd * math.sqrt(252)) if sd else 0.0,
            "n_days": len(vals),
        }
    return {
        "name": name,
        "daily": daily[-400:],
        "trades": trades[-120:],
        "holdings": holdings,
        "stats": stats,
        "spark": _spark([_f(r.get("value")) for r in daily]),
    }


def week_detail(root: Path, week: str) -> dict[str, Any]:
    out_dir = root / "outputs" / week
    jobs: list[dict[str, Any]] = []
    for j in JOBS:
        p = out_dir / "jobs" / f"{j}.status.json"
        state = ""
        seconds: float | int | None = None
        error = ""
        result: dict[str, Any] = {}
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                state = d.get("state", "")
                seconds = d.get("duration_s")
                error = d.get("error") or ""
                res = d.get("result") or {}
                result = {
                    k: (f"[{len(v)}]" if isinstance(v, list) else v)
                    for k, v in res.items()
                    if k != "traceback"
                    and isinstance(v, str | int | float | bool | list)
                    and not (isinstance(v, str) and len(v) > 120)
                }
            except Exception:
                pass
        jobs.append(
            {
                "job": j,
                "state": state or "pending",
                "seconds": seconds,
                "error": error,
                "result": result,
            }
        )
    attention: list[str] = []
    summary = ""
    sp = out_dir / "run_summary.md"
    if sp.exists():
        summary = sp.read_text(encoding="utf-8", errors="replace")
        if "## Needs attention" in summary:
            attention = [
                ln.strip().lstrip("- ").strip()
                for ln in summary.split("## Needs attention", 1)[1].splitlines()
                if ln.strip().startswith("-")
            ]
    fallbacks = [
        ", ".join(f"{k}={v}" for k, v in row.items() if v)
        for row in _read_csv(out_dir / "fallbacks.csv")
    ]
    return {"week": week, "jobs": jobs, "attention": attention, "summary": summary, "fallbacks": fallbacks}


