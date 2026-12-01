# 10 Open items and next steps

Last updated: 2026-11-27.

Remaining work lives in two files at the repository root:

- **`plans/PLAN4.md` Phases 1 to 11 (Devin; build status in `plans/PROGRESS.md`):** complete
  2026-11-17, 484 default tests plus 3 slow, end-to-end verification recorded.
- **`manualwork.md` (Carter only):** the single list of manual work, with checkboxes, replacing
  every manual phase in PLAN.md to PLAN4.md. All ARCTIC/LiteLLM items are deferred to its
  Section G.

A full code and plan review on 2026-11-11 is in `plans/REVIEW5_fable_2026-11-11.md`. Carter approved
three method changes (neutral LLM view E7, strategy sensitivity calibration S8, stop reset G1b) and
PLAN4 now includes them and the review's bug fixes (new Phase 3B, larger Phases 3 and 3A). On
2026-11-12 Carter settled the rest: four pooled main comparisons (G7), a fixed view scale of 0.02
(A8), the Friday 16:00 ET cutoff unchanged (A9), the pilot excluded with a clean start (A7), a
five-day no-price liquidation (U2), the `momentum_only` Kronos fallback (K3), confidence-only
control portfolios for Robust and Resampled MVO (G19), and four skills files (B1). No review
decision is open.

ARCTIC status: the Elpis request was approved (LiteLLM access granted, 1,000 GPU and 10,000 CPU
service units startup allocation, study uses 100 stocks) and Suranga raised the gateway limit to
$100 on 2026-11-27. The LiteLLM UI then turned out to loop on login in every browser, so on
2026-11-27 Carter paused the two gateway models (`enabled: false` in `config/models.yaml`, kept
for re-enable) and the study proceeds with the two API models (`claude-haiku-5.5`, `gpt-6-luna`)
only. Preflight no longer requires the gateway, the ARCTIC key, the VPN or the clock check while
no LiteLLM model is enabled.

The most time-sensitive items in `manualwork.md` (all on the API-model path):

1. Anthropic and OpenAI API keys with spending caps, plus Alpaca, Finnhub and FRED keys, in `.env`.
2. Real API prices and dated `snapshot_id`s in `config/models.yaml`, then `estimate_cost.py`.
3. Desktop setup in WSL (`docs/desktop_setup.md`): clone, venv, Kronos pin, smoke test, backup.
4. Before the pilot: write the four skills files and the placebo, build the 100-stock list, set the
   view-sensitivity threshold and freeze `config/preregistration.yaml` (the main comparisons and
   residual-IC controls are already decided, G7 and G9).
