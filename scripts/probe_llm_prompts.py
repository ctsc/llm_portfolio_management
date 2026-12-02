"""Ad-hoc probe: run every enabled prompt config on a few real stocks through each enabled
API model, write llm_scores.csv rows under $PORTSTUDY_DATA_DIR/outputs/probe-2026-11-27/ so
scripts/estimate_cost.py can read them, and print tokens/cost. Not part of the pipeline."""

from __future__ import annotations

import datetime as dt
import sys

import pandas as pd

from portstudy.config import load_model_registry, load_study_config
from portstudy.data.providers.factory import build_providers
from portstudy.data.snapshot import _build_news_text
from portstudy.dotenv import load_dotenv
from portstudy.llm.cost import CostTable
from portstudy.llm.prompts import assemble_prompt, load_manifest
from portstudy.llm.providers.base import BatchItem, make_custom_id
from portstudy.llm.providers.factory import make_provider
from portstudy.llm.runner import SCORE_COLUMNS, settings_for_model
from portstudy.paths import outputs_dir

TICKERS = {
    "AAPL": ("Apple Inc.", "Technology"),
    "MSFT": ("Microsoft Corporation", "Technology"),
    "JPM": ("JPMorgan Chase & Co.", "Financials"),
}
PROBE_WEEK = "probe-2026-11-27"


def main() -> int:
    load_dotenv()
    cfg = load_study_config()
    registry = load_model_registry()
    manifest = load_manifest()
    table = CostTable(registry)

    providers = build_providers(cfg)
    end = dt.datetime.now(dt.UTC)
    start = end - dt.timedelta(days=7)
    tickers = list(TICKERS)
    news = providers.news.get_news(tickers, start, end)
    news_text = _build_news_text(news, tickers, cfg).set_index("ticker")["news_text"]
    print(f"news rows: {len(news)}; per-stock chars: "
          + ", ".join(f"{t}={len(str(news_text.get(t, '')))}" for t in tickers))

    models = [registry.get(m) for m in cfg.llm.model_ids or [m.id for m in registry.enabled()]]
    prompts = manifest.enabled()
    print(f"models: {[m.id for m in models]}; prompt configs: {[p.id for p in prompts]}")

    rows: list[dict[str, object]] = []
    failures = 0
    for spec in models:
        provider = make_provider(spec)
        settings = settings_for_model(cfg, spec)
        for conf in prompts:
            for tk, (name, sector) in TICKERS.items():
                prompt = assemble_prompt(
                    conf.id,
                    {"ticker": tk, "name": name, "sector": sector},
                    str(news_text.get(tk, "")),
                    cfg,
                    manifest,
                )
                item = BatchItem(
                    custom_id=make_custom_id(spec.id, conf.id, PROBE_WEEK, tk),
                    model=spec.id,
                    config_id=conf.id,
                    week_id=PROBE_WEEK,
                    ticker=tk,
                    prompt=prompt,
                )
                try:
                    res = provider.complete(item, settings)
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    print(f"FAIL {spec.id}/{conf.id}/{tk}: {exc}")
                    continue
                if res.error:
                    failures += 1
                    print(f"ERR  {spec.id}/{conf.id}/{tk}: {res.error} text={res.text[:120]!r}")
                    continue
                usd = table.cost_usd(spec.id, res.tokens_in, res.tokens_cached, res.tokens_out,
                                     spec.kind == "api")
                row: dict[str, object] = {c: "" for c in SCORE_COLUMNS}
                row.update(
                    model=spec.id,
                    config_id=conf.id,
                    ticker=tk,
                    valid=str(res.text.strip().startswith("{")).lower(),
                    tokens_in=res.tokens_in,
                    tokens_cached=res.tokens_cached,
                    tokens_out=res.tokens_out,
                    cost_usd=usd,
                    model_version=res.model_version,
                    prompt_hash=prompt.prompt_hash,
                )
                rows.append(row)
                print(
                    f"ok   {spec.id:18s} {conf.id:10s} {tk:5s} "
                    f"in={res.tokens_in:5d} cached={res.tokens_cached:5d} out={res.tokens_out:4d} "
                    f"usd={usd:.5f} json={row['valid']} ver={res.model_version}"
                )

    out_dir = outputs_dir() / PROBE_WEEK
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=SCORE_COLUMNS).to_csv(out_dir / "llm_scores.csv", index=False)
    print(f"\nwrote {len(rows)} rows to {out_dir / 'llm_scores.csv'}; failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
