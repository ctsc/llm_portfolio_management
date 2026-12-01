# Manual work (Carter only)

Last updated: 2026-11-27. Only the work left that Devin cannot do: accounts, research
content, judgment calls, and a few Windows settings. Completed items were removed on
2026-11-27; the history is in `plans/PROGRESS.md` and `research/02_decisions_log.md`.

**Current mode: API models only.** `gemma-4-31b` and `minimax-m2.7` are `enabled: false` in
`config/models.yaml` (kept for later) because the LiteLLM UI is in a login redirect loop.
The study runs on `claude-haiku-5.5` and `gpt-6-luna`. All LiteLLM/ARCTIC work is in
**Section F (deferred)** at the end - do not work it until the gateway UI is fixed.

Legend: `[ ]` to do. Items marked **(deferred)** live in Section F.

The recurring weekly routine lives in `docs/weekend_checklist.md`, not here.

---

## A. One-time leftovers

- [ ] Delete `portfoliomanagement_olddd` - only after confirming `research/correspondence.md`
      (gitignored) is backed up somewhere other than OneDrive.
- [ ] Optional: add citation numbers to the proposal's Related Work paragraph (documents only).
- [ ] Pause Windows Update: Settings > Windows Update > Pause updates (up to 5 weeks at a
      time). Renew the pause before it runs out during the study (the weekly checklist
      reminds you). Active hours cannot cover a weekend (they max out at 18 hours a day).

## B. Research content (before the freeze)

Decided already (nothing left to choose): LLM view centered on Q0 (E7); Mean-CVaR and
Resampled rescaled on synthetic data before the freeze (S8); stop on a rebalance day resets
the stock's reference price (G1b); four pooled Holm main comparisons, everything else
secondary with every metric saved (G7, G22); view scale 0.02 (A8); news cutoff Friday
16:00 ET (A9); pilot week excluded (A7); no-price liquidation after 5 trading days (U2);
Kronos failure mode `momentum_only` (K3); confidence-only controls for Robust and Resampled
(G19); four skills files plus bare and placebo, `skills_5` off (B1).

- [ ] Review the hypotheses drafted at the end of the proposal
      (`research/current_documents/`) and rewrite each to what you actually expect.
- [x] Review the 4 skills files (`prompts/skills/skills_1_v1.md` to `skills_4_v1.md`, adapted
      from the ai-berkshire four-master framework) and the placebo (`prompts/placebo/
      placebo_v2.md`) and approve or edit the content. Approved 2026-11-27.
      `scripts/check_placebo_length.py`, `scripts/refresh_manifest.py`, and
      `scripts/probe_llm_prompts.py` all pass (36/36 valid JSON, ~$0.005 spent); rerun the
      probe after any content edit (bump the version in the filename and manifest first).
- [x] Read and approve `prompts/base_instructions.md`. Approved 2026-11-27.
- [x] Review and freeze `config/universe.csv` (100 stocks, 9-10 per sector, no thin sectors).
      Approved 2026-11-27; sector-balanced by design (B2), not cap-weighted like the index.
- [ ] Review the S8 calibration output `data_cal/outputs/calibration/summary.md` in WSL
      (or `data/outputs/calibration/summary.md` once it is copied over), then confirm or
      override `strategies.cvar.lam` and `strategies.resampled.draw_scale` in
      `config/study.yaml`.
- [ ] Fill `config/preregistration.yaml`: confirm the four pooled main comparisons, keep the
      residual-IC control list (G9), set `view_sensitivity_min_tracking_error` (G13).
- [ ] Before the freeze: replace the synthetic canary set in `config/canary/` with 10 real
      tickers and their inputs from one past week (G21). Only matters once gateway models
      return; do it anyway so the file is real.
- [ ] If the proposal or paper states the view formula, news timing or CVaR setting, update
      it to E7, S8 and the decisions above.

## C. Dry run

- [ ] Check the 3-4 week real-provider dry run Devin is running in WSL with a scratch
      `PORTSTUDY_DATA_DIR` (never the live `data/` folder - dry-run weeks there would feed
      the trailing IC and starting positions, A7).

## D. Right before the live run (freeze and launch)

- [ ] Set `timing.live_end_date` (A3) and `timing.pilot_week` (A7) in `config/study.yaml`.
- [ ] Set `frozen: true` with `frozen_on: "<date>"` in `config/preregistration.yaml`.
- [ ] From an empty live `data/` folder run `portstudy ledger rebuild`; set
      `llm.gateway.features_frozen: true` (nothing to freeze with no gateway models).
- [ ] Tag the frozen version (`frozen-v4`), push the tag. From then on any change is a new
      version, logged in PROGRESS and flagged in the analysis.
- [ ] Record the API-models-only period in `plans/PROGRESS.md` when the study starts (already
      logged in `research/02_decisions_log.md`).
- [ ] Run the one-week pilot with `python scripts/run_weekend.py`, then
      `portstudy repeat-check --week <pilot week>` (G20). NOTE: repeat check and canary
      baseline cover gateway models only, so with API-only models they write empty tables -
      revisit coverage before the pilot if you want API-model repeatability measured.
- [ ] Review job success, valid-output rates per model and prompt, fallback use, batch
      return times, cost and run time; hand-check trades, costs and stops; read each
      strategy's view shift (G13), large-move flags, removals, expected tracking error vs Q0
      (G13), and that a stop on a rebalance day did not cause a Tuesday sale.
- [ ] Fix engineering problems only; drop or swap a model that failed reliability or cost
      limits, with a PROGRESS entry.
- [ ] Start the live run the week after the pilot passes (A2); the pilot week stays out of
      results.

## E. After the last live week

- [ ] Wait for the following Monday open, then `portstudy closeout` (refuses earlier). Then
      `python scripts/fetch_french_factors.py --force` (once the library covers the study
      window), set `eval.factor_source: french`, run `portstudy eval`, write the paper from
      the report.

## F. ARCTIC LiteLLM gateway - DEFERRED (do not work until the UI is fixed)

Everything below waits on the litellm.rs.gsu.edu UI redirect loop being resolved (server-side
issue on ARCTIC's end; awaiting Andalib as of 2026-11-27). When it works: create the two keys,
run the timing pass, then flip `enabled: true` back on for `gemma-4-31b` and `minimax-m2.7`
in `config/models.yaml` and log the change in PROGRESS.

- [ ] IT help desk incident INC0702105: they are confirming the maximum VPN session length,
      idle timeout, and whether disconnects during maintenance windows can be prevented.
      Record the answer in `research/09_arctic_process_and_model_facts.md`. Either way,
      watch for drops; the run resumes from the last saved unit.
- [ ] Once the UI works: create two keys at https://litellm.rs.gsu.edu/ui, Virtual Keys,
      "+ Create New Key", Team = the project - `portstudy-weekend` (weekly run) and
      `portstudy-dev` (timing runs and tests), so either can be replaced alone. Each is
      shown once: save it in your password manager.
- [ ] Store the weekend key as `ARCTIC_LITELLM_API_KEY` in `~/.env` inside WSL (mode 600,
      never committed, never pasted into chats or files); check access with
      `curl -sS https://litellm.rs.gsu.edu/health/liveliness` on the VPN.
- [ ] `python scripts/smoke_real_services.py --time-gateway 20` per gateway model; replace
      the 4 to 9 hour J4 estimate in README with the measured figure and set
      `llm.concurrency` if ARCTIC allows more or fewer than 4. Read the tokens in, tokens
      out (including MiniMax reasoning), seconds and `finish_reason: length` share it
      prints, then correct the ARCTIC request and `research/04_models_compute_arctic.md`.
- [ ] After the timing run: set each gateway model's `max_output_tokens` (Gemma 300,
      MiniMax 2,000 starting points) and `request_timeout_seconds` (MiniMax 600); replace
      `arctic.gpu_seconds_per_request` with measured values; set
      `llm.gateway.features_frozen: true` once the accepted features are known.
- [ ] Every month during the study (only if gateway models return): check real GPU and CPU
      usage in Elpis and note it in the study log; startup allocations cannot be renewed.
- [ ] If ARCTIC asks for the Code Performance and Scaling document, write it from the
      measured gateway numbers in `data/outputs/gateway_timing.csv`.
- [ ] Re-enable `gemma-4-31b` and `minimax-m2.7` in `config/models.yaml`; the preflight will
      again require `ARCTIC_LITELLM_API_KEY`, the VPN and the clock check. Log in PROGRESS.
