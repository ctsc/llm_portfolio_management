# Defense Guide

Study guide for the oral defense of "Specialized LLM Skills Across Fixed Quantitative Portfolio Optimization Strategies". This file is separate from `STUDY_GUIDE.md` (concepts and codebase). Read that first for the mechanics; this file covers format, talk structure, hard questions and papers.

Conventions:
- `[FILL]` marks a fact that is not in the repo yet. Do not guess it in the room; fill it first.
- Hypothesis labels follow `config/preregistration.yaml`: H1, H2, H3, H5 are the four primary tests (Holm). H4 is exploratory (strategy ranking, regimes, earnings weeks). H5 is skills vs placebo.
- Reference status is in `research/14_defense_references.md`.

---

## 1. Facts to confirm with Parag first

Send these in one message. Do not decide any of them for him.

- Talk length, and whether questions come during the talk or after.
- Whether a written report is expected, or slides only.
- Who the second professor is, and their background (finance, ML, systems).
- Whether final live-run results are required, or an early readout is fine.
- Whether slides go out in advance.
- Room, equipment, remote or in person.
- Forms or signatures needed on the day.
- What the "not limited to" clause in the project requirements covers.
- Unverified: the research report said the GSU catalog requires a written report plus an oral exam for the CS MS project option. The catalog page could not be fetched. The Graduate Handbook and Parag take precedence.

---

## 2. How to frame the talk

- Position it as a pre-registered forward test with an early readout, not a finished backtest.
- Time split: about 50% problem, design and inference; about 20% early evidence; the rest on limitations and contributions.
- Show the minimum detectable effect before any result.
- Put the freeze date and the deviations-from-preregistration slide early.
- Label every interim look as descriptive.
- Answer structure for every question: headline, support, boundary.
  - Headline: one sentence that answers.
  - Support: one fact or number from the repo.
  - Boundary: what the study does not claim.

Suggested shape (confirm length with Parag):
- 18 to 22 minute talk.
- 16 to 20 main slides.
- 15 to 25 backup slides.
- Leave 20 to 30 minutes for questions; expect interruptions.

---

## 3. Slide rules

- Assertion-evidence: a sentence title that states the point, then visual evidence under it.
- One message per slide.
- Bullets are fragments, not sentences.
- No speaker notes in the deck. Keep notes and the cheat sheet outside it.
- Every number on a slide must trace to a repo file or be marked `[FILL]`.
- Diagrams to keep: pipeline, Black-Litterman blend, model by prompt grid, timeline, power chart.

---

## 4. Claim vs not-claim

| Claim | Do not claim |
|---|---|
| A forward, pre-registered test of whether LLM views and skills prompts change ranking quality and portfolio outcomes | That LLMs beat the market |
| Four primary tests (H1, H2, H3, H5) with Holm correction | That exploratory results (H4, regimes, earnings weeks) are confirmatory |
| Minimum detectable weekly IC is about 0.059 for one test and about 0.07 under Holm with four tests | That a null result proves no effect; it means no effect above the MDE |
| Skills vs placebo (H5) isolates domain content from extra text | That any prompt is fully inert to an LLM |
| FF5 plus momentum regressions are descriptive | Factor alpha, since 7 coefficients from about 23 weekly points is thin |
| Temperature 0 with a seed keeps variation small and G20 measures what remains | That gateway outputs are identical across runs |

MDE formula: $\mathrm{MDE}\approx(z_{1-\alpha/2}+z_{0.8})\cdot 0.10/\sqrt{T}$

---

## 5. Top likely hard questions

Each answer: headline, support, boundary.

### Design and inference

1. **Why only about 23 weeks? Is that enough?**
   - Headline: enough to detect large effects, not small ones.
   - Support: MDE in section 4; the design reports it up front.
   - Boundary: a null means "below the MDE", and the run continues to at least April 1, 2027 if possible `[FILL: confirm]`.

2. **Why pool across models, prompts and strategies?**
   - Headline: it keeps the number of primary tests at four.
   - Support: regression with model fixed effects and week-clustered standard errors.
   - Boundary: per-model and per-strategy results are exploratory (Benjamini-Hochberg).

3. **How do you handle multiple testing?**
   - Headline: Holm over H1, H2, H3, H5; BH for the rest; H4 uncorrected and labeled exploratory.
   - Support: `config/preregistration.yaml`.
   - Boundary: interim looks are descriptive unless alpha spending was pre-registered `[FILL: confirm none]`.

4. **Why sign-flip tests and block bootstrap instead of plain t-tests?**
   - Headline: few weeks, dependent observations.
   - Support: exact sign-flip when T is 24 or less; Newey-West and week clustering elsewhere.
   - Boundary: still low power, which is why the MDE is shown.

5. **What was frozen, and when?**
   - Headline: `[FILL: freeze date]`.
   - Support: `config/preregistration.yaml` currently has `frozen: false`; freeze before the first live week.
   - Boundary: list every deviation on the deviations slide.

6. **Why is the FF5 plus momentum regression only descriptive?**
   - Headline: 7 coefficients from about 23 observations.
   - Support: daily active returns help but are autocorrelated; Newey-West applied.
   - Boundary: no alpha claim.

### LLM-specific

7. **Look-ahead bias: does the LLM already know these prices?**
   - Headline: the test is forward, so the weeks being scored did not exist at training time `[FILL: confirm model cutoffs vs start date]`.
   - Support: Glasserman and Lin show look-ahead and distraction effects in backtests.
   - Boundary: models may still know pre-start history and company facts.

8. **Temperature 0 and reproducibility.**
   - Headline: temperature 0 with a seed does not guarantee identical outputs.
   - Support: PLAN4 D4; G20 repeat check measures the residual variation. Literature: "Same Prompt, Different Answer" reports low exact reproduction for API models.
   - Boundary: results are one draw per stock per week.
   - Open risk: a developer blog dated 2026-11-26 reports `gpt-6-luna` rejects `temperature: 0` with HTTP 400. Check with a real call before the pilot. Config sends 0 for all models.

9. **Why not use higher temperature, as the model cards recommend?**
   - Headline: 0 minimizes variation; both open-weight cards recommend 1.0.
   - Support: PLAN4 D4 states the reason.
   - Boundary: a sensitivity check is outside scope unless Parag asks.

10. **Is skills vs bare just a prompt-length effect?**
    - Headline: yes, partly, which is why H5 uses a placebo.
    - Support: skills files within 5% of mean skills length; placebo within 2%.
    - Boundary: no text is fully inert.

11. **What is in the skills files?**
    - Headline: `[FILL: skills_1 to skills_4 focus, one line each]`.
    - Support: `config/prompts_manifest.yaml`.
    - Boundary: skills_5 is disabled by default.

12. **Why a -5 to 5 rating with low, likely, high?**
    - Headline: gives a view and an uncertainty in integers the model handles reliably.
    - Support: the neutral view is centered so a rating of 0 changes nothing (E7).
    - Boundary: H3b tests narrow vs wide ranges; the mapping and tau in Black-Litterman are `[FILL]`.

### Portfolio and evaluation

13. **Why Black-Litterman?**
    - Headline: it blends a baseline prior with views in a principled way.
    - Support: baseline is Kronos plus momentum; LLM views enter as views.
    - Boundary: the view-to-return mapping and tau are `[FILL]`; view sensitivity threshold is `null` in the preregistration.

14. **Why these five strategies, and what is Q0?**
    - Headline: MVO, Mean-CVaR, Robust, Resampled, Top-K (K=20), each with its own no-LLM baseline Q0.
    - Support: active return is measured against each strategy's own Q0.
    - Boundary: controls are HRP, equal weight, and confidence-only controls for Robust and Resampled.

15. **Transaction costs and turnover.**
    - Headline: `[FILL: cost model, bps]`.
    - Support: Sharpe is net of T-bill; costs are applied in G22 `[FILL: confirm]`.
    - Boundary: economic threshold `[FILL]`.

16. **Only 100 stocks. Is the universe biased?**
    - Headline: 100 S&P 500 names, sector balanced, so large-cap and liquid.
    - Support: DeMiguel et al. style comparisons of naive vs optimized portfolios are run on similar sets.
    - Boundary: no small-cap or non-US claim.

17. **Why is Kronos only a baseline and not a result?**
    - Headline: it is the same for every condition, so differences come from the LLM view.
    - Support: Kronos-base (102M parameters) runs locally on an RTX 3050.
    - Boundary: Kronos quality is not being evaluated.

### Operations and scope

18. **What did the pilot find?**
    - Headline: `[FILL: pilot results]`.
    - Support: one-week pilot before the live run.
    - Boundary: pilot data is not part of the primary tests `[FILL: confirm]`.

19. **What happens if a model is deprecated or the gateway changes mid-run?**
    - Headline: weekly model checks catch it; the change is logged as a deviation.
    - Support: PLAN4 weekly checks.
    - Boundary: a changed model ends that model's confirmatory series `[FILL: confirm policy]`.

20. **Cost.**
    - Headline: worst case about $3.40 per weekend and about $82 over 24 weeks on the ARCTIC gateway.
    - Support: Gemma $0.10 in and out per million tokens; MiniMax $0.30 in, $1.20 out. Limit is $100, not a hard cap.
    - Boundary: paid API budget for Claude Haiku 5.5 and GPT-6 Luna is `[FILL]`.

21. **What is the contribution?**
    - Headline: a pre-registered, forward, multi-model, multi-strategy test with a placebo control and a power analysis.
    - Support: most prior work is backtests on a single strategy.
    - Boundary: no claim of deployable alpha.

22. **What would change your conclusion?**
    - Headline: a primary effect above the MDE in either direction, or a failed placebo check.
    - Support: pre-stated analysis plan.
    - Boundary: exploratory findings only generate hypotheses.

---

## 6. Elevator anchors

- One sentence: a pre-registered forward test of whether LLM views, and domain skills prompts, add value on top of fixed quantitative portfolio strategies.
- Why forward: avoids look-ahead bias.
- Why placebo: separates domain content from extra text.
- Why power: shows what the study can and cannot detect.
- Why descriptive: about 23 weeks is short.

---

## 7. Rehearsal plan

- Run 1: talk alone, timed, no slides edits.
- Run 2: talk to a friend; collect interruptions.
- Run 3: mock defense with 10 questions from section 5.
- Run 4: lightning round, 30-second answers, headline only.
- Run 5: mock defense with someone from finance or statistics.
- Run 6: full dress run in the room if possible.
- Day before: re-read sections 4 and 5, skim the top 15 papers table.

---

## 8. Top 15 papers to read

Read in this order. Status codes and details are in `research/14_defense_references.md`.

| # | Paper | Why it matters for the defense |
|---|---|---|
| 1 | Lopez-Lira and Tang 2023, arXiv 2304.07619 | The paper the field cites for LLM stock prediction; expect questions about it |
| 2 | Lopez-Lira, Tang and Zhu 2025, arXiv 2504.14765 | Companion work on LLM return prediction; see `research/08` |
| 3 | Glasserman and Lin 2023, arXiv 2309.17322 | Look-ahead bias and distraction effect; core to the forward-test argument |
| 4 | Lee et al., arXiv 2504.14345 | Closest prior work on LLM views in portfolio construction; see `research/08` entry 1 |
| 5 | SkillsBench, arXiv 2602.12670 | Evidence on skills files; see `research/08` entry 6 |
| 6 | Kronos, arXiv 2508.02739 | Baseline forecasting model; venue not stated on arXiv |
| 7 | Gao, Jiang and Yan, arXiv 2512.23847 | Related LLM finance evidence; see `research/08` entry 9 |
| 8 | Ye et al., arXiv 2605.16895 | Related work in `research/08` entry 31 |
| 9 | Black and Litterman 1992, Financial Analysts Journal 48(5) | The blend that turns views into weights |
| 10 | Harvey, Liu and Zhu 2016, Review of Financial Studies 29(1) | Multiple testing in finance; supports Holm and the t-stat hurdle argument |
| 11 | Bailey and Lopez de Prado 2014, Journal of Portfolio Management 40(5) | Deflated Sharpe ratio; supports PSR and DSR |
| 12 | Arnott, Harvey and Markowitz 2019, Journal of Financial Data Science 1(1) | Research protocol for ML in finance; supports pre-registration |
| 13 | Ledoit and Wolf 2008, Journal of Empirical Finance 15(5) | Sharpe ratio difference test used in G22 |
| 14 | DeMiguel, Garlappi and Uppal 2009, Review of Financial Studies 22(5) | Why equal weight is a hard control to beat |
| 15 | "Same Prompt, Different Answer", Research Square preprint | Supports the temperature 0 reproducibility caveat |

Full list, including slide design and statistics sources: `research/14_defense_references.md`. Proposal references: `research/08_literature_and_references.md`.
