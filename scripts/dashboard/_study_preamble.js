/* ---------- The study (MS project brief) ---------- */
const STUDY_QS=[
 ["1","Do the LLM's stock ratings beat my quant baseline at ranking names?","I compare how well the model's ratings line up with next-week returns against how well my baseline score does, on the same stocks the same week. I also check a residual version that nets out momentum, size, volatility, beta, sector, and a few factor loadings, so I'm not just rediscovering the baseline."],
 ["2","When I feed those ratings into a strategy, does the portfolio actually do better?","For every strategy I run two books: one with the LLM views, and a Q0 twin that uses only the baseline. The gap between them (active return, tracking error, information ratio) is what I care about. I also look at whether the Black-Litterman tilt itself ranks stocks better than Q0's tilt."],
 ["3","Do the specialized skills prompts help more than a bare prompt or a placebo?","I run the same models with bare instructions, with a long placebo that looks like a skills file but says nothing useful, and with four real skills lenses. If skills only beat bare because they're longer, the placebo should look the same. If skills are real content, they should beat both."],
 ["4","Which strategies benefit from LLM views, and which ones don't?","I rank the five strategies by how much active return they pick up vs their Q0 twin, and I look at rough splits (up vs down weeks, high vs low vol, earnings weeks). This is exploratory: I'm trying to see the pattern, not claim a single winner yet."],
 ["5","How much of what I see is just market luck?","I check whether the active returns still look interesting after accounting for common market factors (Fama-French five plus momentum), and I keep the placebo in the mix so \"any long prompt helped\" doesn't get mistaken for skill."]
];
const STUDY_JOBS_DETAIL=[
 ["J1","Snapshot","I freeze everything the rest of the week is allowed to see.",
  "<p><strong>What it runs.</strong> I pull the 100-stock universe, about a year of daily prices, that week's news up to Friday 4pm ET, reference data (name, sector, market cap), the risk-free rate, and earnings dates. I run data checks for missing days, stale or bad prices, extreme moves, short history, and delistings.</p><p><strong>Why.</strong> Every later job has to work from the same frozen snapshot. If news or prices could keep changing after the cutoff, the ratings would be looking into the future.</p><p><strong>How.</strong> Only provider-originated price rows enter the append-only raw ledger. Checks either forward-fill for the models or drop the stock for the week, depending on the rule. The snapshot is what J2, the LLM calls, and J7 all read.</p>"],
 ["J2","Baseline","I build the non-LLM view of the week: scores, covariance, and the equilibrium prior.",
  "<p><strong>What it runs.</strong> Momentum features, Kronos forecasts (20 five-day price paths per stock on the GPU), the baseline score and forecast spread, Ledoit-Wolf covariance, and the market-cap prior.</p><p><strong>Why.</strong> This is the quant floor every LLM view gets compared against, and the risk model every strategy shares.</p><p><strong>How.</strong> Kronos runs in batches sized for the desktop GPU. If Kronos fails for the week, I fall back to momentum-only for that week and flag it. J4 does not wait on J2; J7 does.</p>"],
 ["J3","Batch submit","I send the hosted-model rating jobs.",
  "<p><strong>What it runs.</strong> One API call per stock per prompt type for Claude and GPT through their batch APIs.</p><p><strong>Why.</strong> Hosted models are cheaper and more reliable asynchronously; I don't block the weekend pipeline waiting on interactive responses.</p><p><strong>How.</strong> Prompts are assembled from the shared prefix (base instructions plus skills or placebo) plus the stock's ticker, name, sector, and news. Temperature is 0. I record request IDs so J5 can collect them.</p>"],
 ["J4","Open weights","I run the gateway / local open-weight models.",
  "<p><strong>What it runs.</strong> Gemma and MiniMax (and any other open-weight models in the book) through ARCTIC's LiteLLM gateway or the local GPU path.</p><p><strong>Why.</strong> Part of the project is comparing hosted APIs with open-weight models under the same prompts and portfolio stack.</p><p><strong>How.</strong> One worker pool per model with its own concurrency, response cache, retries, and a cost guard. J4 does not wait for J2 to finish.</p>"],
 ["J5","Batch collect","I wait until every hosted batch rating is back.",
  "<p><strong>What it runs.</strong> Polling of the batch APIs until each submitted job returns a JSON rating (or fails).</p><p><strong>Why.</strong> J6 and J7 need a complete source record before I can decide fallbacks or lock weights.</p><p><strong>How.</strong> I store validity, tokens, cost headers, and the low / likely / high fields. Incomplete sources are visible to J6's deadline rule.</p>"],
 ["J6","Fallback plan","I decide which sources are healthy enough to steer portfolios this week.",
  "<p><strong>What it runs.</strong> Schema validation on every source. Invalid rate above 15%, or unfinished 30 minutes before the Monday lock, marks that source failed for the week.</p><p><strong>Why.</strong> A half-broken source should not silently invent views. I'd rather that source trade its Q0 weights than pollute the week.</p><p><strong>How.</strong> The fallback plan is written to disk. J7 reads it and, for failed sources, uses baseline-only views for every strategy on that source.</p>"],
 ["J7","Weights","I turn views into locked portfolio weights for Monday.",
  "<p><strong>What it runs.</strong> Residualization of LLM scores, Black-Litterman, every enabled strategy for every healthy source, each strategy's Q0, Robust/Resampled conf-only controls, and HRP / equal weight. Then <code>locked.json</code>.</p><p><strong>Why.</strong> This is the decision step. After lock, the books are fixed; later prices only evaluate them.</p><p><strong>How.</strong> J7 waits for J2, for open-weight completion (or failure marks), and for J6. Weights are long-only, sum to 1, 5% cap. Lock deadline is Monday 9am ET.</p>"],
 ["J8","Replay","I evaluate last week's lock at real prices.",
  "<p><strong>What it runs.</strong> Monday-open fills from the ledger, daily marks through the week, trading costs, stops / take-profits, corporate actions, and rank IC for each source.</p><p><strong>Why.</strong> Decisions were made before these prices existed. Replay is how I get honest P&amp;L and ranking skill without lookahead.</p><p><strong>How.</strong> J8 runs the following weekend as catch-up, once the trading week is complete. It never uses this week's newly locked weights to fill \"this\" Monday; those wait for the next J8.</p>"],
 ["J9","Backup","I archive the week's artifacts.",
  "<p><strong>What it runs.</strong> A dated zip of the data directory and a hash check.</p><p><strong>Why.</strong> The live book has to be recoverable and auditable for the rest of the project.</p><p><strong>How.</strong> Backup runs after replay. Optional rsync to a second location can be configured.</p>"]
];
const STUDY_PROMPTS_META=[
 ["bare","Control","Plain rating task","The model only gets the shared rating instructions and that week's news. No skills lens on top. This is the no-skills floor I compare every skills file against."],
 ["placebo","Control","Length without content","A long harbor-city reading passage, length-matched to a skills file, with no investing advice. If a long prompt helps just because it's long, placebo should look like skills."],
 ["skills_1","Skills","Buffett / economic moat","Read the week's news as a business owner would: is the competitive position getting stronger or weaker? Demand, pricing power, moat threats, and whether the news is durable or one-off."],
 ["skills_2","Skills","Munger / inversion","Start from failure. List the ways this stock underperforms next week (guidance misses, event risk, second-order effects, incentives, crowded trades), then rate from that inverted view."],
 ["skills_3","Skills","Duan Yongping / customer value","Ask whether the news is real evidence about the product customers pay for: adoption, recurring revenue, word-of-mouth, pricing power, and whether you can still say in one sentence what the company sells."],
 ["skills_4","Skills","Li Lu / capital allocation","Focus on who is allocating capital and whether the trend looks durable: dividends, buybacks, debt actions, judgment under pressure, insider alignment, compounding shifts vs fads."]
];
const STUDY_STRATS_DETAIL=[
__STRATS__
];
function vStudy(){
  const jump=(id,label)=>`<a href="#${id}" onclick="event.preventDefault();document.getElementById('${id}').scrollIntoView({behavior:'smooth',block:'start'})">${label}</a>`;
  const promptAcc=STUDY_PROMPTS_META.map(([id,role,lens,sum])=>{
    const body=(STUDY_PROMPT_BODIES&&STUDY_PROMPT_BODIES[id])||"(prompt file not loaded)";
    return acc(`${esc(id)} <span style="color:var(--faint);font-weight:500">· ${esc(lens)}</span><span class="acc-tag">${esc(role)}</span>`,
      `<p>${esc(sum)}</p><div class="prompt-md">${esc(body)}</div><p style="font-size:12.5px;color:var(--faint)">This is the shared prefix the model sees. The stock block (ticker, name, sector, news, "respond with JSON") is appended at call time.</p>`,false);
  }).join("");
  const jobAcc=STUDY_JOBS_DETAIL.map(([j,n,one,html])=>acc(`<span style="font-family:var(--mono);color:var(--green);margin-right:8px">${j}</span>${esc(n)}<span class="acc-tag">job</span>`,`<p>${esc(one)}</p>${html}`,false)).join("");
  const stratAcc=STUDY_STRATS_DETAIL.map(([name,sub,html])=>acc(`${esc(name)} <span style="color:var(--faint);font-weight:500">· ${esc(sub)}</span>`,html,false)).join("");
  $("view").innerHTML=`
  <div class="study-jump">
    ${jump("s-rq","My questions")}${jump("s-design","What I keep fixed")}${jump("s-week","How a week runs")}${jump("s-method","How a rating becomes a trade")}${jump("s-prompts","What I ask the models")}${jump("s-strats","Strategies")}${jump("s-id","How I check myself")}${jump("s-eval","How I measure")}${jump("s-data","Data")}
  </div>

  <div class="study-hero">
    <div class="eyebrow">Georgia State University · MS Computer Science project · Carter Tierney · advisor Dr. Parag Tamhankar</div>
    <h3>I'm testing whether specialized LLM skills can improve fixed quant portfolio strategies, and which strategies they help or hurt.</h3>
    <p>This is my MS project. Each week I ask language models to rate 100 large US stocks from that week's news. Those ratings become Black-Litterman views that steer five portfolio methods I keep fixed. I run the same week two ways for each strategy: once with the LLM views, and once with only my quant baseline (the Q0 twin). The gap between those two books is the heart of the project.</p>
    <p>I built it as a live weekly system on my desktop (WSL2 and a local GPU), not as a historical backtest. Models may already have seen old news and prices, so I only evaluate them on weeks that unfold after the ratings are locked. Live trading in the simulator started the week of November 27, 2026. The only network calls are the LLM requests themselves.</p>
    <div class="study-meta"><span><b>Main comparison</b> LLM-steered book vs Q0 twin</span><span><b>Live start</b> week of Nov 27, 2026</span><span><b>Universe</b> 100 S&amp;P 500 names</span></div>
  </div>

  <div class="study-sec" id="s-rq">
    <h2>My questions</h2>
    <p class="study-lead">These are the questions I'm trying to answer. Under each one is how I'm looking at it.</p>
    <div class="study-rq">
      ${STUDY_QS.map(([id,q,a])=>`<div class="rq"><div class="id">${esc(id)}</div><div><div class="q">${esc(q)}</div><div class="a">${esc(a)}</div></div></div>`).join("")}
    </div>
  </div>

  <div class="study-sec" id="s-design">
    <h2>What I keep fixed vs what I let change</h2>
    <p class="study-lead">The point of the design is simple: when two books differ, I want to know why. So I freeze the market week, the risk model, the trading rules, and the random seeds, and I only change the views or the strategy objective.</p>
    <div class="study-split">
      <div class="study-col">
        <h4>Held the same every week</h4>
        <p>These pieces are the floor. They don't get to explain an LLM effect, because every book sees them.</p>
        <ul>
          <li><b>Universe and clock.</b> The same 100 sector-balanced S&amp;P 500 names. News and prices cut off Friday at 4pm ET. Weights lock by Monday 9am ET.</li>
          <li><b>Quant baseline.</b> Momentum plus Kronos forecasts, always combined the same way, with view strength fixed at 0.02 so a short noisy IC history can't silently turn a view off.</li>
          <li><b>Risk and Black-Litterman.</b> Ledoit-Wolf covariance, the same equilibrium prior, the same absolute-view stack. Strategies share one posterior per source; they don't get private LLM signals.</li>
          <li><b>Trading rules.</b> Long-only, weights sum to 1, 5% max position, 10 bp costs, stop at −8% and take-profit at +15% of average cost.</li>
          <li><b>Shared randomness.</b> CVaR scenarios and Resampled draws use the same seeds across sources inside a week, so books differ through views, not lucky Monte Carlo noise.</li>
        </ul>
      </div>
      <div class="study-col">
        <h4>Allowed to differ</h4>
        <p>These are the knobs I'm actually studying.</p>
        <ul>
          <li><b>Which model wrote the ratings</b> (hosted APIs and open-weight models in the book).</li>
          <li><b>Which prompt</b> the model saw: bare, placebo, or one of four skills lenses.</li>
          <li><b>Which strategy</b> consumed the posterior: MVO, Mean-CVaR, Robust, Resampled, or Top-K.</li>
          <li><b>Which view path</b> that strategy used: LLM-steered, Q0 (baseline only), or conf-only on Robust and Resampled.</li>
          <li><b>Forecast-free floors</b> HRP and equal weight, which never read views at all.</li>
        </ul>
      </div>
    </div>
    ${acc("Source vs portfolio (the distinction I keep straight)",
      `<p>A <strong>source</strong> is one model with one prompt for one week. Ranking skill (did the ratings order stocks well?) lives on the source.</p>
       <p>A <strong>portfolio</strong> is one strategy run on one source's views, or on Q0, or as a no-forecast control. Returns, turnover, and trading costs live on the portfolio.</p>
       <p>Question 1 is about sources. Question 2 is about portfolios. Mixing those two is how it's easy to talk past yourself.</p>`,false)}
  </div>

  <div class="study-sec" id="s-week">
    <h2>How a week runs</h2>
    <p class="study-prose">Friday at 4pm ET I freeze news and prices for the week. Over the weekend I build the baseline, collect LLM ratings, solve every portfolio, and lock weights before Monday's open. I don't fill those weights until the <em>following</em> weekend's replay, once that Monday-to-Monday stretch has real prices. Decisions are always made before the prices they get scored on.</p>
    <p class="study-lead">Open a job for what it runs, why it's there, and how it works.</p>
    ${jobAcc}
  </div>

  <div class="study-sec" id="s-method">
    <h2>How a rating becomes a trade</h2>
    <p class="study-lead">End-to-end path from an LLM JSON rating to fills in the simulated book. Strategy-specific behavior is in the Strategies section below.</p>
    ${__METHOD__}
  </div>

  <div class="study-sec" id="s-prompts">
    <h2>What I ask the models</h2>
    <p class="study-prose">Every call gets the same facts: ticker, name, sector, and that week's news up to the cutoff. Temperature is 0, one stock per call, JSON only with low / likely / high and a short rationale. Skills files are length-matched within 5%; the placebo is matched within 2%, so length alone shouldn't win.</p>
    <p class="study-lead">Open a prompt to read the full markdown the model sees as its shared prefix.</p>
    ${promptAcc}
  </div>

  <div class="study-sec" id="s-strats">
    <h2>Strategies</h2>
    <p class="study-prose">All five steered strategies read the same Black-Litterman posterior for a given source. What changes is the objective. Building the system made it obvious that LLM views do not hit every strategy the same way: some mostly feel direction, some also feel confidence, and some barely move because their risk term drowns a small weekly tilt.</p>
    ${stratAcc}
  </div>

  <div class="study-sec" id="s-id">
    <h2>How I check I'm not fooling myself</h2>
    <p class="study-lead">Controls I built in so a nice chart doesn't get a free pass. Open one for the detail.</p>
    ${acc("Q0 twin — same strategy, no LLM",
      `<p>For every steered book I keep a Q0 twin: identical strategy, baseline view only. Active return, tracking error, and information ratio are all measured against that twin. If the LLM views don't beat Q0 after costs, they didn't help that strategy that week.</p>`,false)}
    ${acc("Bare and placebo — content vs length",
      `<p>Bare is the rating task with no skills file. Placebo is a long filler document matched to skills length. Skills have to beat both before I treat them as specialized content. If skills only beat bare, length or verbosity might be doing the work.</p>`,false)}
    ${acc("Conf-only — confidence without direction",
      `<p>Robust and Resampled can change weights when view uncertainty changes, even if the rating is 0. Conf-only keeps the LLM's \(\\Omega_L\) but sets the directional signal to zero. That splits "the model was sure" from "the model was bullish." MVO and Top-K don't need this under my centering rule; a zero rating already matches Q0 for them.</p>`,false)}
    ${acc("HRP and equal weight — no forecasts",
      `<p>These never read \(\\mu_{BL}\). They're the floor for whether any views, LLM or baseline, are earning their keep after trading costs.</p>`,false)}
    ${acc("Residualization — don't double-count the baseline",
      `<p>I regress the LLM's likely rating on \(z_b\) and keep the residual. Without that step, a model that vaguely agrees with momentum would look skilled even if it added nothing.</p>`,false)}
    ${acc("Common random numbers — same draws inside a week",
      `<p>CVaR scenarios and Resampled draws share seeds across sources, Q0, and shuffles inside a week. Two books then differ because their views differ, not because one got a luckier Monte Carlo path.</p>`,false)}
    ${acc("No lookahead — lock before the scored prices exist",
      `<p>Ratings use news and prices only through Friday 4pm ET. Weights lock before Monday open. Replay fills with ledger prices that were not available when the decision was made. That's the whole point of running this live instead of backtesting LLMs on old headlines.</p>`,false)}
  </div>

  <div class="study-sec" id="s-eval">
    <h2>How I measure results</h2>
    <p class="study-prose">Evaluation only reads ratings, weights, and returns I already saved. It doesn't spend more on LLM calls.</p>
    ${acc("What I compare",
      `<p>The main contrasts are LLM vs baseline ranking skill, steered vs Q0 tilt and portfolio active return, skills vs bare, and skills vs placebo. I also compute strategy-by-strategy active returns and market / volatility / earnings-week splits. Flat results stay in the record; a null is still an answer for this project.</p>`,false)}
    ${acc("Portfolio and ranking stats",
      `<p>For books: returns, Sharpe net of the T-bill, drawdown, tracking error and information ratio vs Q0, turnover, trading costs, view shift, stop counts. For sources: weekly rank IC and residual IC. For the luck check: active returns against Fama-French five factors plus momentum.</p>`,false)}
  </div>

  <div class="study-sec" id="s-data">
    <h2>Data</h2>
    <div class="study-split">
      <div class="study-col">
        <h4>What I pull in</h4>
        <ul>
          <li><b>Prices and news</b> — Alpaca SIP feed; about a year of history; a week of news per name</li>
          <li><b>Names, sectors, market caps</b> — Yahoo Finance; last good value carried forward if a fetch fails</li>
          <li><b>Risk-free rate</b> — FRED, for Sharpe</li>
          <li><b>Earnings dates</b> — Finnhub, for earnings-week splits in question 4</li>
          <li><b>Price-path forecasts</b> — Kronos on my local GPU at a pinned commit</li>
        </ul>
      </div>
      <div class="study-col">
        <h4>If I need the longer writeup</h4>
        <ul>
          <li><b>docs/design.md</b> — stage-by-stage design</li>
          <li><b>plans/PLAN2.md</b> — formula sheet</li>
          <li><b>config/study.yaml</b> — every frozen setting</li>
          <li><b>Models &amp; API</b> — live cost and validity on this dashboard</li>
        </ul>
      </div>
    </div>
  </div>`;
}
