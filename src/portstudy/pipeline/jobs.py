"""Weekly jobs J1 to J9.

Each job takes named inputs, writes named outputs, and can be re-run safely
(same inputs should give the same outputs).
"""

from __future__ import annotations

import datetime as dt
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from portstudy import calendar as cal
from portstudy.baseline.combine import build_baseline, read_baseline, read_baseline_meta
from portstudy.config import repo_root
from portstudy.data import ledger
from portstudy.data.snapshot import make_snapshot, read_snapshot, snapshot_exists
from portstudy.data.universe import build_universe, removed_tickers, universe_path
from portstudy.hashing import sha256_file, stable_hash
from portstudy.io import read_csv, read_json, write_json_atomic
from portstudy.llm.cache import LlmCache
from portstudy.llm.runner import WeekRunner, lock_deadline, read_scores
from portstudy.logging_setup import current_run_id
from portstudy.optimize import (
    WeekInputs,
    build_conf_only_weights,
    build_control_weights,
    build_q0_weights,
    build_weights,
    copy_q0_as,
    existing_q0_weights,
    portfolio_ics,
    posterior_dir,
    posterior_for_q0,
    posterior_for_source,
    read_weights_meta,
    weights_dir,
)
from portstudy.paths import ledger_dir, snapshot_dir, week_output_dir
from portstudy.pipeline import fallback as fb
from portstudy.pipeline import fallback_ledger as fl
from portstudy.pipeline.context import RunContext
from portstudy.pipeline.status import JobStatus, hash_paths, read_status, run_job
from portstudy.risk.covariance import build_risk_model
from portstudy.risk.prior import build_prior
from portstudy.sim import PriceBook, WeekPlan, replay_all
from portstudy.types import PortfolioId, RatingSource, StrategyName
from portstudy.views.ic import ICStore, rank_ic, weekly_returns
from portstudy.views.residualize import valid_scores


class LockViolation(RuntimeError):
    pass


def _config_hash(ctx: RunContext) -> str:
    return stable_hash(
        {
            "study": ctx.cfg.model_dump(),
            "models": ctx.run_registry().model_dump(),
            "manifest": ctx.run_manifest().model_dump(),
            "synthetic": ctx.synthetic,
        }
    )


def _week_runner(ctx: RunContext, week_id: str) -> WeekRunner:
    return WeekRunner(
        week_id,
        ctx.cfg,
        ctx.run_registry(),
        read_snapshot(week_id),
        synthetic=ctx.synthetic,
        manifest=ctx.run_manifest(),
        providers=ctx.llm_providers or None,
        cache=LlmCache(),
        logger=ctx.log("llm"),
        stub_seed=ctx.stub_seed,
        clock=ctx.now,
    )


def _universe(ctx: RunContext, week_id: str) -> pd.DataFrame:
    """The frozen universe file; built once from the first cutoff and never rebuilt by code."""
    path = universe_path(ctx.cfg, synthetic=ctx.synthetic)
    if not path.exists():
        as_of = cal.cutoff_day(ctx.live_start_week if ctx.synthetic else week_id)
        return build_universe(as_of, ctx.cfg, ctx.providers(), out_path=path, print_table=False)
    return read_csv(path)


# Fallback ledger feeders (N6 (5)). Each derives its rows from the files the job just wrote, so a
# rerun upserts the same rows instead of adding new ones.

_SNAPSHOT_KINDS = {
    "market_cap_carried": "market_cap_carried",
    "market_cap_missing": "market_cap_missing",
    "missing_days": "forward_filled_prices",
    "crash_removal": "removed_stock",
    "removed_from_study": "removed_stock",
}


def _ledger_snapshot(week_id: str) -> None:
    issues = read_snapshot(week_id).issues
    rows: list[dict[str, str]] = []
    for issue in issues.to_dict("records"):
        code, rule = str(issue["code"]), str(issue["rule"])
        kind = _SNAPSHOT_KINDS.get(code) or ("skipped_stock" if rule == "skip_stock" else "")
        if kind:
            rows.append(
                {
                    "kind": kind,
                    "job": "J1",
                    "ticker": str(issue["ticker"]),
                    "reason": f"{code}: {issue['message']}",
                }
            )
    fl.record_many(week_id, rows)


def _ledger_sources(ctx: RunContext, week_id: str, plan: fb.FallbackPlan) -> None:
    from portstudy.llm.runner import read_run_status, settings_for_model

    rows: list[dict[str, str]] = []
    scores = read_scores(week_id)
    statuses = read_run_status(week_id)
    for source in ctx.sources():
        if plan.statuses.get(source.key) == "fallback":
            rows.append(
                {
                    "kind": "fallback_q0",
                    "job": "J6",
                    "source": source.key,
                    "reason": plan.reasons.get(source.key, ""),
                }
            )
        sub = scores[(scores["model"] == source.model) & (scores["config_id"] == source.config_id)]
        if len(sub):
            flags = sub["fallback_flag"].fillna("").astype(str)
            n_provider = int((flags == "provider_error").sum())
            n_invalid = int((~sub["valid"].astype(bool)).sum()) - n_provider
            if n_provider:
                rows.append(
                    {
                        "kind": "provider_error",
                        "job": "J4",
                        "source": source.key,
                        "reason": f"{n_provider} of {len(sub)} requests",
                    }
                )
            if n_invalid > 0:
                rows.append(
                    {
                        "kind": "invalid_output",
                        "job": "J6",
                        "source": source.key,
                        "reason": f"{n_invalid} of {len(sub)} answers invalid",
                    }
                )
        status = statuses.get(source.key)
        if status is not None:
            settings = settings_for_model(ctx.cfg, ctx.registry.get(source.model))
            for name, wanted, got in (
                ("seed", settings.send_seed, status.send_seed),
                ("json_mode", settings.json_mode, status.json_mode),
            ):
                if wanted and got is False:
                    rows.append(
                        {
                            "kind": "feature_disabled",
                            "job": "J4",
                            "source": source.key,
                            "reason": f"gateway rejected {name}; disabled for the run",
                        }
                    )
    fl.record_many(week_id, rows)


def _ledger_weights(ctx: RunContext, week_id: str, plan: fb.FallbackPlan) -> None:
    """Record weight-level degradations and cross-check them against J6's plan (N6 (5))."""
    log = ctx.log("weights")
    rows: list[dict[str, str]] = []
    if plan.no_rebalance:
        rows.append(
            {
                "kind": "no_rebalance",
                "job": "J7",
                "portfolio": "*",
                "reason": plan.no_rebalance_reason,
            }
        )
        fl.record_many(week_id, rows)
        return
    first_solver = ctx.cfg.optimizer.solvers[0] if ctx.cfg.optimizer.solvers else ""
    for key in ctx.portfolio_keys():
        if not (weights_dir(week_id) / f"{key}.meta.json").exists():
            continue
        meta = read_weights_meta(week_id, key)
        if meta.get("decision_source") == "fallback_q0":
            rows.append(
                {
                    "kind": "fallback_q0",
                    "job": "J7",
                    "portfolio": key,
                    "source": str(meta.get("source") or ""),
                    "reason": str(meta.get("reason", "")),
                }
            )
        flag = meta.get("fallback_flag")
        if flag:
            rows.append(
                {"kind": "solver_fallback", "job": "J7", "portfolio": key, "reason": str(flag)}
            )
        elif meta.get("strategy") == "mvo" and meta.get("solver") not in ("", first_solver):
            rows.append(
                {
                    "kind": "solver_next",
                    "job": "J7",
                    "portfolio": key,
                    "reason": f"solved by {meta.get('solver')} after {first_solver} failed",
                }
            )
        if meta.get("solver_status") == "optimal_inaccurate":
            rows.append(
                {
                    "kind": "optimal_inaccurate",
                    "job": "J7",
                    "portfolio": key,
                    "reason": "solver status optimal_inaccurate",
                }
            )
        source = meta.get("source")
        planned = bool(source) and plan.statuses.get(str(source)) == "fallback"
        served = meta.get("decision_source") == "fallback_q0"
        if source and planned and not served:
            log.warning(
                "fallback_ledger_mismatch",
                extra={
                    "extra_fields": {
                        "week_id": week_id,
                        "portfolio": key,
                        "detail": "planned fallback not served",
                    }
                },
            )
        if source and served and not planned and meta.get("reason") != "lock_deadline":
            log.warning(
                "fallback_ledger_mismatch",
                extra={
                    "extra_fields": {
                        "week_id": week_id,
                        "portfolio": key,
                        "detail": "fallback served without a plan",
                    }
                },
            )
    fl.record_many(week_id, rows)


def _ledger_liquidations(weeks: list[str], keys: list[str]) -> None:
    from portstudy.sim.records import read_trades

    by_week: dict[str, list[dict[str, str]]] = {}
    for key in keys:
        trades = read_trades(key)
        if not len(trades):
            continue
        hits = trades[trades["reason"] == "no_price_liquidation"]
        for week, ticker, date in zip(hits["week_id"], hits["ticker"], hits["date"]):
            by_week.setdefault(str(week), []).append(
                {
                    "kind": "no_price_liquidation",
                    "job": "J8",
                    "portfolio": key,
                    "ticker": str(ticker),
                    "reason": f"sold at the last close on {date}",
                }
            )
    for week, rows in by_week.items():
        if week in weeks:
            fl.record_many(week, rows)


# J1 -------------------------------------------------------------------------------------------


def J1_snapshot(ctx: RunContext, week_id: str) -> JobStatus:
    uni_path = universe_path(ctx.cfg, synthetic=ctx.synthetic)
    inputs = stable_hash(
        {
            "week": week_id,
            "cfg": _config_hash(ctx),
            "universe": sha256_file(uni_path) if uni_path.exists() else None,
        }
    )

    def fn() -> dict[str, Any]:
        universe = _universe(ctx, week_id)
        ref = make_snapshot(week_id, ctx.cfg, ctx.providers(), universe, logger=ctx.log("snapshot"))
        snap = read_snapshot(week_id)
        _ledger_snapshot(week_id)
        return {
            "path": str(ref.path),
            "n_included": len(snap.included_tickers),
            "cutoff_date": ref.cutoff_date.isoformat(),
        }

    return run_job(
        week_id,
        "J1",
        inputs,
        fn,
        force=ctx.force,
        outputs=lambda: [snapshot_dir(week_id) / "manifest.json"],
    )


# J2 -------------------------------------------------------------------------------------------


def _snapshot_hash(week_id: str) -> str | None:
    path = snapshot_dir(week_id) / "manifest.json"
    return sha256_file(path) if path.exists() else None


def J2_baseline(ctx: RunContext, week_id: str) -> JobStatus:
    inputs = stable_hash({"snapshot": _snapshot_hash(week_id), "cfg": _config_hash(ctx)})

    def fn() -> dict[str, Any]:
        if not snapshot_exists(week_id):
            raise FileNotFoundError(f"no snapshot for {week_id}; run J1 first")
        snap = read_snapshot(week_id)
        base = build_baseline(week_id, ctx.cfg, snap, logger=ctx.log("baseline"))
        risk = build_risk_model(week_id, ctx.cfg.risk, snap, tickers=list(base["ticker"]))
        build_prior(week_id, ctx.cfg.risk, risk, snap.reference)
        meta = read_baseline_meta(week_id)
        if meta.get("kronos_fallback"):
            fl.record(week_id, "kronos_fallback", str(meta.get("reason", "")), "J2", portfolio="*")
        return {
            "n_stocks": len(base),
            "alpha": risk.alpha,
            "kronos_fallback": bool(meta.get("kronos_fallback", False)),
        }

    folder = week_output_dir(week_id)
    return run_job(
        week_id,
        "J2",
        inputs,
        fn,
        force=ctx.force,
        outputs=lambda: [
            folder / "baseline.csv",
            folder / "baseline_meta.json",
            folder / "prior.csv",
            folder / "sigma_matrix.csv",
        ],
    )


# J3 to J5 (LLM) -----------------------------------------------------------------------------


def _llm_inputs(ctx: RunContext, week_id: str) -> str:
    return stable_hash(
        {
            "snapshot": _snapshot_hash(week_id),
            "cfg": _config_hash(ctx),
            "registry": ctx.run_registry().model_dump(),
            "prompts": hash_paths([repo_root() / "config" / "prompts_manifest.yaml"]),
        }
    )


def J3_api_submit(ctx: RunContext, week_id: str) -> JobStatus:
    def fn() -> dict[str, Any]:
        runner = _week_runner(ctx, week_id)
        out: dict[str, Any] = {}
        for model in ctx.api_models():
            handles = runner.submit_api(model, allow_over_budget=ctx.allow_over_budget)
            out[model] = [h.batch_id for h in handles]
        return out

    return run_job(week_id, "J3", _llm_inputs(ctx, week_id), fn, force=ctx.force)


def J4_open_weight_infer(ctx: RunContext, week_id: str) -> JobStatus:
    def fn() -> dict[str, Any]:
        # PLAN3 phase 3: no J2 gate. The LLM calls never read the Kronos output, so J4 runs
        # alongside the Kronos job; J7 is the step that waits for J2, J4 and J6.
        from portstudy.llm.health import mark_sources_failed, unhealthy_models

        out: dict[str, Any] = {}
        unhealthy = unhealthy_models(week_id)
        models = []
        for model in ctx.open_weight_models():
            if model in unhealthy:  # marked failed by the gateway health check (N1)
                out[model] = {"skipped": "gateway_health_check_failed"}
            else:
                models.append(model)

        def run_model(model: str) -> dict[str, Any]:
            # Each worker owns a WeekRunner with the model's own `llm.concurrency` pool and
            # writes only that model's record files; run_status.json writes take a shared lock.
            s = _week_runner(ctx, week_id).run_open_weight(model)
            result: dict[str, Any] = {
                "n_calls": s.n_calls,
                "n_cached": s.n_cached,
                "n_invalid": s.n_invalid,
                "n_provider_retries": s.n_provider_retries,
                "n_provider_error": s.n_provider_error,
            }
            if s.aborted:  # review fix M2: authentication failure is model-wide
                result["aborted"] = s.aborted
            return result

        results: dict[str, dict[str, Any]] = {}
        if ctx.cfg.llm.parallel_models and len(models) > 1:
            with ThreadPoolExecutor(max_workers=len(models)) as pool:
                futures = {model: pool.submit(run_model, model) for model in models}
                for model, future in futures.items():
                    try:
                        results[model] = future.result()
                    except Exception as exc:  # one model crashing must not stop the others
                        results[model] = {
                            "crashed": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
        else:
            for model in models:
                try:
                    results[model] = run_model(model)
                except Exception as exc:
                    results[model] = {
                        "crashed": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
        log = ctx.log("llm")
        crashed: list[str] = []
        for model in models:
            result = results[model]
            out[model] = result
            if result.get(
                "aborted"
            ):  # the model's sources go to the N1 fallback; the week proceeds
                log.error(
                    "model_failed",
                    extra={"extra_fields": {"model": model, "error": result["aborted"]}},
                )
                mark_sources_failed(ctx, week_id, [model], str(result["aborted"]))
            elif result.get("crashed"):
                log.error(
                    "model_crashed",
                    extra={
                        "extra_fields": {
                            "model": model,
                            "error": result["crashed"],
                            "traceback": result.pop("traceback", ""),
                        }
                    },
                )
                crashed.append(f"{model}: {result['crashed']}")
        if crashed:
            # Every other model has finished and kept its records; J4 fails so a rerun resumes the
            # crashed model from its cache (or J6 marks it by N1 at the lock margin).
            raise RuntimeError("open-weight worker crashed for " + "; ".join(crashed))
        # N5: a finished model must have a record (valid, invalid or provider_error) for every
        # planned request; anything left unrecorded fails J4 so a rerun resumes it. Aborted
        # models (authentication, budget) write no records by design and were just marked failed.
        aborted_models = {model for model in models if results[model].get("aborted")}
        counter = _week_runner(ctx, week_id)
        unrecorded = [
            f"{model}: {counter.n_unrecorded(model)}"
            for model in models
            if model not in aborted_models and counter.n_unrecorded(model) > 0
        ]
        if unrecorded:
            raise RuntimeError(
                "open-weight run left requests without records: " + ", ".join(unrecorded)
            )
        return out

    from portstudy.llm.health import unhealthy_models as _unhealthy

    # The health result is an input: a rerun after the gateway recovers runs J4 again.
    inputs = stable_hash(
        {"llm": _llm_inputs(ctx, week_id), "unhealthy": sorted(_unhealthy(week_id))}
    )
    return run_job(week_id, "J4", inputs, fn, force=ctx.force)


def J5_api_collect(ctx: RunContext, week_id: str) -> JobStatus:
    def fn() -> dict[str, Any]:
        from portstudy.pipeline import progress

        runner = _week_runner(ctx, week_id)
        out: dict[str, Any] = {}
        pending = False
        done_batches = 0
        total_batches = 0
        parts: list[str] = []
        for model in ctx.api_models():
            runner.collect_api(model)
            states = runner.poll_api(model)
            out[model] = states
            d = sum(1 for s in states.values() if s == "done")
            done_batches += d
            total_batches += len(states)
            parts.append(f"{model} {d}/{len(states)}")
            if any(s not in ("done",) for s in states.values()):
                pending = True
        out["pending"] = pending
        progress.update(
            week_id,
            "J5",
            done_batches,
            total_batches,
            force=True,
            stage="batches: " + " · ".join(parts),
        )
        return out

    return run_job(week_id, "J5", _llm_inputs(ctx, week_id), fn, force=True, pending_ok=True)


# J6 -------------------------------------------------------------------------------------------


def J6_validate(ctx: RunContext, week_id: str) -> JobStatus:
    scores_path = week_output_dir(week_id) / "llm_scores.csv"
    inputs = stable_hash(
        {
            "scores": sha256_file(scores_path) if scores_path.exists() else None,
            "j2": read_status(week_id, "J2").state,
            "now": ctx.now().isoformat(),
        }
    )

    def fn() -> dict[str, Any]:
        plan = fb.FallbackPlan(week_id=week_id)
        if read_status(week_id, "J2").state != "done":
            plan.no_rebalance = True
            plan.no_rebalance_reason = "baseline_unavailable"
            fb.write_plan(plan)
            return {"no_rebalance": True, "reason": plan.no_rebalance_reason}
        runner = _week_runner(ctx, week_id)
        now = ctx.now()
        # DECISION(N1): a run not finished `lock_margin_minutes` before the lock is a failure,
        # which leaves J7 time to write the weights before the deadline itself.
        deadline = lock_deadline(week_id, ctx.cfg) - dt.timedelta(
            minutes=ctx.cfg.pipeline.lock_margin_minutes
        )
        incomplete: list[str] = []
        for source in ctx.sources():
            status = runner.assess_run(source.model, source.config_id, now=now, deadline=deadline)
            if status.state == "ok":
                plan.statuses[source.key] = "normal"
            elif status.state == "failed":
                plan.statuses[source.key] = "fallback"
                plan.reasons[source.key] = status.reason
            else:
                incomplete.append(f"{source.key} ({status.reason})")
        if incomplete:
            # Before the margin deadline there is still time: do not write a plan yet.
            raise RuntimeError(
                "runs still incomplete before the lock margin: " + ", ".join(incomplete)
            )
        fb.write_plan(plan)
        _ledger_sources(ctx, week_id, plan)
        n_fb = sum(1 for s in plan.statuses.values() if s == "fallback")
        return {"n_fallback": n_fb, "reasons": plan.reasons}

    return run_job(week_id, "J6", inputs, fn, force=True)


# J7 -------------------------------------------------------------------------------------------


def _previous_week_with_weights(week_id: str, portfolio: str) -> str | None:
    prev = cal.prev_week_id(week_id)
    for _ in range(60):
        if (weights_dir(prev) / f"{portfolio}.csv").exists():
            return prev
        prev = cal.prev_week_id(prev)
    return None


def _ic_history_sha256() -> str | None:
    path = ICStore().path
    return sha256_file(path) if path.exists() else None


def j7_inputs_hash(ctx: RunContext, week_id: str) -> str:
    """Everything J7 reads: the plan, the week's model inputs, the config and (review fix M8)
    the IC history, whose trailing ICs set the view weights."""
    folder = week_output_dir(week_id)
    plan_file = folder / "fallback_plan.json"
    lock = read_weights_lock(week_id)
    if lock is not None and "ic_history_sha256" in lock:
        ic_hash: str | None = lock["ic_history_sha256"]  # locked weights are final
    else:
        ic_file = ICStore().path
        ic_hash = sha256_file(ic_file) if ic_file.exists() else None
    return stable_hash(
        {
            "plan": sha256_file(plan_file) if plan_file.exists() else None,
            "baseline": hash_paths(
                [
                    folder / "baseline.csv",
                    folder / "prior.csv",
                    folder / "sigma_matrix.csv",
                    folder / "llm_scores.csv",
                ]
            ),
            "ic_history": ic_hash,
            "cfg": _config_hash(ctx),
        }
    )


def _check_j7_prerequisites(ctx: RunContext, week_id: str, plan: fb.FallbackPlan) -> None:
    """PLAN3 phase 3: J7 refuses to run until J6 is done and, unless J6 planned a hold, J2 is done
    and J4 is done or every open-weight source already carries its fallback mark."""
    if read_status(week_id, "J6").state != "done":
        raise RuntimeError("J6 (validate) is not done; J7 waits for it")
    if plan.no_rebalance:
        return
    if read_status(week_id, "J2").state != "done":
        raise RuntimeError("J2 (baseline, including the forecaster) is not done; J7 waits for it")
    if read_status(week_id, "J4").state != "done":
        open_weight = [f"{m}__{p}" for m in ctx.open_weight_models() for p in ctx.prompt_ids()]
        unmarked = [k for k in open_weight if plan.statuses.get(k) != "fallback"]
        if unmarked:
            raise RuntimeError(
                "J4 (open-weight inference) is not done and these sources have no fallback mark; "
                f"J7 waits for it: {unmarked[:5]}"
            )


def J7_weights(ctx: RunContext, week_id: str) -> JobStatus:
    inputs = j7_inputs_hash(ctx, week_id)

    def fn() -> dict[str, Any]:
        now = ctx.now()
        deadline = lock_deadline(week_id, ctx.cfg)
        if now > deadline:
            raise LockViolation(
                f"lock time {now.isoformat()} is after the deadline {deadline.isoformat()}"
            )
        plan = fb.read_plan(week_id)
        if plan is None:
            raise FileNotFoundError("fallback_plan.json missing; run J6 first")
        _check_j7_prerequisites(ctx, week_id, plan)
        log = ctx.log("weights")
        entries: list[dict[str, Any]] = []
        if plan.no_rebalance:
            entries.append(
                {"portfolio": "*", "status": "no_rebalance", "reason": plan.no_rebalance_reason}
            )
            fb.write_log(week_id, entries)
            _ledger_weights(ctx, week_id, plan)
            write_json_atomic(
                {
                    "week_id": week_id,
                    "locked_at": now.isoformat(),
                    "no_rebalance": True,
                    "files": {},
                    "ic_history_sha256": _ic_history_sha256(),
                },
                weights_dir(week_id) / "locked.json",
            )
            return {"no_rebalance": True}
        inputs_week = WeekInputs.load(week_id)
        store = ICStore()
        ic_b, _ = portfolio_ics(week_id, ctx.cfg, store, ctx.live_start_week)
        summary: dict[str, Any] = {}
        # Phase 3A checkpoint: portfolios already solved for these exact inputs (a run killed
        # mid-J7) are kept; only the rest are solved. A forced run solves everything again.
        done_path = week_output_dir(week_id) / "j7_done.json"
        done: dict[str, str] = read_json(done_path) if done_path.exists() and not ctx.force else {}

        def reusable(key: str) -> bool:
            folder = weights_dir(week_id)
            return (
                done.get(key) == inputs
                and (folder / f"{key}.csv").exists()
                and (folder / f"{key}.meta.json").exists()
            )

        def mark_done(key: str) -> None:
            done[key] = inputs
            write_json_atomic(done, done_path)

        q0_posterior = posterior_for_q0(inputs_week, ctx.cfg, ic_b, logger=log)
        q0_results: dict[str, Any] = {}
        for strategy in ctx.cfg.strategies.enabled:
            q0_key = PortfolioId.q0(strategy).key
            kept = existing_q0_weights(week_id, strategy) if reusable(q0_key) else None
            if kept is not None:
                q0_results[strategy] = kept
                summary[q0_key] = {"ic_b": ic_b, "solver": kept.solver, "resumed": True}
                continue
            q0 = build_q0_weights(
                week_id,
                ctx.cfg,
                ic_b,
                inputs=inputs_week,
                previous_week=_previous_week_with_weights(week_id, q0_key),
                logger=log,
                strategy=strategy,
                posterior=q0_posterior,
            )
            q0_results[strategy] = q0
            summary[q0_key] = {"ic_b": ic_b, "solver": q0.solver}
            mark_done(q0_key)
        for name in ctx.cfg.strategies.controls:
            if reusable(name):
                summary[name] = {"solver": read_weights_meta(week_id, name).get("solver")}
                continue
            control = build_control_weights(week_id, name, ctx.cfg, inputs_week, log)
            summary[name] = {"solver": control.solver}
            mark_done(name)

        def copy_q0(
            source: RatingSource,
            strategy: StrategyName,
            decision_source: str,
            reason: str = "",
            fallback: bool = False,
        ) -> None:
            key = PortfolioId.steered(strategy, source).key
            q0_key = PortfolioId.q0(strategy).key
            weight_folder = weights_dir(week_id)
            shutil.copyfile(weight_folder / f"{q0_key}.csv", weight_folder / f"{key}.csv")
            meta = read_json(weight_folder / f"{q0_key}.meta.json")
            source_scores = inputs_week.scores_for(source.model, source.config_id)
            endpoints = (
                {str(value) for value in source_scores["endpoint"] if str(value)}
                if "endpoint" in source_scores
                else set()
            )
            meta.update(
                {
                    "portfolio": key,
                    "strategy": strategy,
                    "source": source.key,
                    "endpoint": next(iter(endpoints))
                    if len(endpoints) == 1
                    else "mixed"
                    if endpoints
                    else "",
                    "decision_source": decision_source,
                    "use_llm_view": False,
                    "view_shift": 0.0,
                    "fallback": fallback,
                    "run_id": current_run_id(),
                    "portfolio_kind": "steered",
                    "expected_te_vs_q0": 0.0,  # a Q0 copy has no tracking error
                    "conf_only_uncertainty_ratio": 1.0,
                }
            )
            if reason:
                meta["reason"] = reason
            else:
                meta.pop("reason", None)
            write_json_atomic(meta, weight_folder / f"{key}.meta.json")
            if fallback:
                entries.append(
                    {
                        "portfolio": key,
                        "status": "fallback",
                        "reason": reason,
                        "decision_source": "fallback_q0",
                    }
                )

        q0_posterior_path = posterior_dir(week_id) / "Q0.csv"
        from portstudy.pipeline import progress

        progress.start(week_id, "J7")
        conf_strategies = [
            s for s in ctx.cfg.strategies.conf_only_controls if s in ctx.cfg.strategies.enabled
        ]
        n_sources = len(ctx.sources())
        for i_source, source in enumerate(ctx.sources()):
            progress.update(week_id, "J7", i_source, n_sources, force=i_source == 0)
            source_status = plan.status_for(source.key)
            _, ic_l = portfolio_ics(
                week_id,
                ctx.cfg,
                store,
                ctx.live_start_week,
                source.model,
                source.config_id,
                fallback_weeks=fb.fallback_weeks(source.key),
            )
            source_posterior = None
            if source_status != "fallback" and ctx.now() < deadline:
                source_posterior = posterior_for_source(
                    inputs_week, source, ctx.cfg, ic_b, ic_l, logger=log, q0_post=q0_posterior
                )
            else:
                shutil.copyfile(
                    q0_posterior_path,
                    posterior_dir(week_id) / f"{source.key}.csv",
                )
            for strategy in ctx.cfg.strategies.enabled:
                key = PortfolioId.steered(strategy, source).key
                reason = plan.reason_for(source.key)
                if source_status == "fallback":
                    copy_q0(source, strategy, "fallback_q0", reason, fallback=True)
                    summary[key] = {"fallback": True, "reason": reason}
                    continue
                if ctx.now() >= deadline:
                    copy_q0(source, strategy, "fallback_q0", "lock_deadline", fallback=True)
                    summary[key] = {"fallback": True, "reason": "lock_deadline"}
                    continue
                if source_posterior is None:
                    copy_q0(source, strategy, "llm")
                    summary[key] = {
                        "use_llm_view": False,
                        "solver": q0_results[strategy].solver,
                    }
                    continue
                q0 = q0_results[strategy]
                if reusable(key):
                    meta = read_weights_meta(week_id, key)
                    summary[key] = {
                        "ic_l": ic_l,
                        "use_llm_view": meta.get("use_llm_view"),
                        "solver": meta.get("solver"),
                        "n_invalid": meta.get("n_invalid"),
                        "resumed": True,
                    }
                    if meta.get("fallback_flag"):
                        entries.append(
                            {
                                "portfolio": key,
                                "status": "normal",
                                "reason": meta["fallback_flag"],
                                "decision_source": "llm",
                            }
                        )
                    continue
                w = build_weights(
                    week_id,
                    source.model,
                    source.config_id,
                    ctx.cfg,
                    ic_b,
                    ic_l,
                    inputs=inputs_week,
                    previous_week=_previous_week_with_weights(
                        week_id, PortfolioId.steered(strategy, source).key
                    ),
                    logger=log,
                    strategy=strategy,
                    posterior=source_posterior,
                    q0_weights=q0.weights,
                    q0_post=q0_posterior,
                )
                summary[key] = {
                    "ic_l": ic_l,
                    "use_llm_view": w.use_llm_view,
                    "solver": w.solver,
                    "n_invalid": w.n_invalid,
                }
                mark_done(key)
                if w.fallback_flag:
                    entries.append(
                        {
                            "portfolio": key,
                            "status": "normal",
                            "reason": w.fallback_flag,
                            "decision_source": "llm",
                        }
                    )
            for strategy in conf_strategies:
                key = PortfolioId.conf(strategy, source).key
                reason = plan.reason_for(source.key)
                if source_status == "fallback" or ctx.now() >= deadline:
                    # A source fallback week applies the same fallback to its controls.
                    why = reason if source_status == "fallback" else "lock_deadline"
                    copy_q0_as(
                        week_id,
                        strategy,
                        key,
                        {
                            "source": source.key,
                            "decision_source": "fallback_q0",
                            "portfolio_kind": "conf_only",
                            "fallback": True,
                            "reason": why,
                        },
                    )
                    summary[key] = {"fallback": True, "reason": why}
                    continue
                if reusable(key):
                    summary[key] = {"resumed": True}
                    continue
                conf_w = build_conf_only_weights(
                    week_id,
                    source.model,
                    source.config_id,
                    ctx.cfg,
                    ic_b,
                    ic_l,
                    inputs=inputs_week,
                    previous_week=_previous_week_with_weights(week_id, key),
                    logger=log,
                    strategy=strategy,
                    q0_weights=q0_results[strategy].weights,
                    q0_post=q0_posterior,
                )
                summary[key] = {"solver": conf_w.solver, "conf_only": True}
                mark_done(key)
        progress.update(week_id, "J7", n_sources, n_sources)
        fb.write_log(week_id, entries)
        _ledger_weights(ctx, week_id, plan)
        files = {
            p.name: sha256_file(p)
            for p in sorted(weights_dir(week_id).iterdir())
            if p.is_file() and p.name != "locked.json"
        }
        write_json_atomic(
            {
                "week_id": week_id,
                "locked_at": ctx.now().isoformat(),
                "deadline": deadline.isoformat(),
                "files": files,
                "ic_history_sha256": _ic_history_sha256(),
            },
            weights_dir(week_id) / "locked.json",
        )
        return {"n_portfolios": len(files) // 2, "summary": summary}

    return run_job(
        week_id,
        "J7",
        inputs,
        fn,
        force=ctx.force,
        outputs=lambda: [weights_dir(week_id) / "locked.json"],
    )


# J8 -------------------------------------------------------------------------------------------


def weeks_with_weights() -> list[str]:
    from portstudy.paths import outputs_dir

    return sorted(p.parent.parent.name for p in outputs_dir().glob("*/weights/locked.json"))


def build_plans(ctx: RunContext, weeks: list[str]) -> dict[str, list[WeekPlan]]:
    """Weekly plans per portfolio from the stored weights and fallback logs."""
    keys = ctx.portfolio_keys()
    plans: dict[str, list[WeekPlan]] = {k: [] for k in keys}
    for w in weeks:
        for key in keys:
            status = fb.week_status_for(w, key)
            path = weights_dir(w) / f"{key}.csv"
            if status == "no_rebalance" or not path.exists():
                plans[key].append(WeekPlan(w, None, "hold", "no_rebalance"))
                continue
            weights = read_csv(path).set_index("ticker")["weight"].astype(float)
            pid = PortfolioId.parse(key)
            meta_path = weights_dir(w) / f"{key}.meta.json"
            decision_source = (
                read_weights_meta(w, key).get("decision_source", "") if meta_path.exists() else ""
            )
            if decision_source not in ("q0", "control", "llm", "fallback_q0"):  # old metas
                decision_source = (
                    "q0"
                    if pid.is_q0
                    else "control"
                    if pid.is_control
                    else "fallback_q0"
                    if status == "fallback"
                    else "llm"
                )
            plans[key].append(
                WeekPlan(
                    w,
                    weights,
                    decision_source,  # type: ignore[arg-type]
                    status,  # type: ignore[arg-type]
                    removed=frozenset(removed_tickers(through_week=w)),
                )
            )
    return plans


def update_ic_history(ctx: RunContext, weeks: list[str], book: PriceBook) -> int:
    """Score every week whose return window has closed; idempotent upsert into the IC store."""
    led = ledger.read_ledger()
    actions = ledger.read_actions()
    last = book.last_date
    store = ICStore()
    rows: list[dict[str, Any]] = []
    for w in weeks:
        if last is None or cal.window_end_date(w) > last:
            continue
        rets = weekly_returns(led, w, actions).set_index("ticker")["ret"]
        base_path = week_output_dir(w) / "baseline.csv"
        if not base_path.exists():
            continue
        base = read_baseline(w).set_index("ticker")
        rows.append(
            {
                "week_id": w,
                "signal": "baseline",
                "model": "",
                "config_id": "",
                "rank_ic": rank_ic(base["z_b"], rets),
                "n_stocks": int(base["z_b"].notna().sum()),
            }
        )
        scores = read_scores(w)
        for source in ctx.sources():
            sub = scores[
                (scores["model"] == source.model) & (scores["config_id"] == source.config_id)
            ]
            signal = valid_scores(sub).set_index("ticker")["likely"]
            rows.append(
                {
                    "week_id": w,
                    "signal": "llm_raw",
                    "model": source.model,
                    "config_id": source.config_id,
                    "rank_ic": rank_ic(signal, rets) if len(signal) else float("nan"),
                    "n_stocks": len(signal),
                }
            )
            path = posterior_dir(w) / f"{source.key}.csv"
            posterior = read_csv(path).set_index("ticker") if path.exists() else pd.DataFrame()
            z_l = posterior["z_L"].dropna() if "z_L" in posterior else pd.Series(dtype=float)
            tilt = posterior["tilt"].dropna() if "tilt" in posterior else pd.Series(dtype=float)
            rows.extend(
                [
                    {
                        "week_id": w,
                        "signal": "llm_resid",
                        "model": source.model,
                        "config_id": source.config_id,
                        "rank_ic": rank_ic(z_l, rets) if len(z_l) else float("nan"),
                        "n_stocks": len(z_l),
                    },
                    {
                        "week_id": w,
                        "signal": "combined",
                        "model": source.model,
                        "config_id": source.config_id,
                        "rank_ic": rank_ic(tilt, rets) if len(tilt) else float("nan"),
                        "n_stocks": len(tilt),
                    },
                ]
            )
    if rows:
        store.upsert(rows)
    return len(rows)


def refresh_ledger(ctx: RunContext, through: dt.date) -> int:
    """Append raw prices for every ledger ticker up to `through` (never rewriting old days)."""
    led = ledger.read_ledger()
    uni_path = universe_path(ctx.cfg, synthetic=ctx.synthetic)
    tickers = set(led["ticker"].astype(str)) if len(led) else set()
    if uni_path.exists():
        tickers |= set(read_csv(uni_path)["ticker"].astype(str))
    tickers |= set(ctx.cfg.universe.etf_proxies)
    if not tickers:
        return 0
    last = max(led["date"]) if len(led) else through - dt.timedelta(days=7)
    if last >= through:
        return 0
    providers = ctx.providers()
    start = last + dt.timedelta(days=1)
    prices = providers.prices.get_prices(sorted(tickers), start, through)
    actions = providers.prices.get_corporate_actions(sorted(tickers), start, through)
    n = ledger.append_prices(prices, logger=ctx.log("ledger")) if len(prices) else 0
    if len(actions):
        ledger.append_actions(actions)
    return n


def replay_weeks(ctx: RunContext, week_id: str) -> list[str]:
    """Every calendar week to replay through `week_id` (review fix H2): a week without
    `locked.json` is still replayed as `no_rebalance`. DECISION(A7): with `live_start_week`
    scoring every portfolio starts from cash at the first live week's Monday open, so pilot
    and dry-run weights on disk are never replayed."""
    locked = [w for w in weeks_with_weights() if w <= week_id]
    if week_id not in locked and (week_output_dir(week_id) / "fallback_plan.json").exists():
        locked.append(week_id)
    if not locked:
        return []
    first = min(locked)
    if ctx.cfg.views.ic_history_start == "live_start_week":
        first = max(first, ctx.live_start_week)
    if first > max(locked):
        return []
    return cal.weeks_between(first, max(locked))


def J8_replay_score(ctx: RunContext, week_id: str) -> JobStatus:
    def fn() -> dict[str, Any]:
        # Marks run through the latest close: bring the ledger up to today first.
        today = ctx.now().date()
        n_new = refresh_ledger(ctx, cal.prev_trading_day(today, inclusive=True))
        weeks = replay_weeks(ctx, week_id)
        book = PriceBook(ledger.read_ledger(), ledger.read_actions())
        hashes = replay_all(ctx.cfg, build_plans(ctx, weeks), book)
        _ledger_liquidations(weeks, ctx.portfolio_keys())
        n_ic = update_ic_history(ctx, weeks, book)
        return {
            "weeks": weeks,
            "n_portfolios": len(hashes),
            "ic_rows": n_ic,
            "ledger_rows_added": n_new,
            "ledger_last_date": book.last_date.isoformat() if book.last_date else None,
        }

    ledger_path = ledger_dir() / "prices_raw.csv"
    inputs = stable_hash(
        {
            "ledger": sha256_file(ledger_path) if ledger_path.exists() else None,
            "weights": hash_paths([weights_dir(w) / "locked.json" for w in weeks_with_weights()]),
        }
    )
    return run_job(week_id, "J8", inputs, fn, force=ctx.force)


# J9 -------------------------------------------------------------------------------------------


def J9_backup(ctx: RunContext, week_id: str) -> JobStatus:
    def fn() -> dict[str, Any]:
        from portstudy.backup import run_backup

        path = run_backup(week_id, ctx.cfg, logger=ctx.log("backup"))
        return {"path": str(path)}

    inputs = stable_hash(
        {
            "week": week_id,
            "j8": read_status(week_id, "J8").finished_at,
            "j7": read_status(week_id, "J7").finished_at,
        }
    )
    return run_job(week_id, "J9", inputs, fn, force=ctx.force)


JOBS = {
    "J1": J1_snapshot,
    "J2": J2_baseline,
    "J3": J3_api_submit,
    "J4": J4_open_weight_infer,
    "J5": J5_api_collect,
    "J6": J6_validate,
    "J7": J7_weights,
    "J8": J8_replay_score,
    "J9": J9_backup,
}


def run_named(ctx: RunContext, job: str, week_id: str) -> JobStatus:
    if job not in JOBS:
        raise KeyError(f"unknown job {job}; choose from {sorted(JOBS)}")
    return JOBS[job](ctx, week_id)


_ET = ZoneInfo("America/New_York")


def current_week(now: dt.datetime) -> str:
    """The week whose cutoff close is the most recent one at or before `now`.

    Review fixes M4 and M10: `now` is read in America/New_York (DST-aware), and the week rolls
    forward only at the cutoff day's close (16:00 ET, 13:00 on an early close), so a run started
    on the cutoff day before the close does not freeze a snapshot without that day's bar; this
    also holds when the cutoff is not a Friday (for example a Thursday before a Friday holiday).
    A naive `now` is taken as ET.
    """
    local = now.astimezone(_ET) if now.tzinfo else now
    day = local.date()
    friday = day + dt.timedelta(days=(4 - day.weekday()) % 7)
    week = cal.week_id(friday)
    while True:
        cutoff = cal.cutoff_day(week)
        if cutoff < day:
            return week
        if cutoff == day:
            close = dt.time(13, 0) if cal.is_early_close(cutoff) else dt.time(16, 0)
            if local.time() >= close:
                return week
        week = cal.prev_week_id(week)


def read_weights_lock(week_id: str) -> dict[str, Any] | None:
    path = weights_dir(week_id) / "locked.json"
    return read_json(path) if path.exists() else None


def week_folder(week_id: str) -> Path:
    return week_output_dir(week_id)
