# Build the Study page JS and splice it into dashboard_app/page.py.
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = Path(__file__).with_name("dashboard_app") / "page.py"


def js(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def eq(tex: str) -> str:
    return f"eqBlock({js(tex)})"


def sk(rows: list[tuple[str, str]]) -> str:
    return "symKey([" + ",".join(f"[{js(a)},{js(b)}]" for a, b in rows) + "])"


def acc(title: str, body: str) -> str:
    return f"acc({js(title)},{body},false)"


def strat(name: str, sub: str, body: str) -> str:
    return f"[{js(name)},{js(sub)},{body}]"


STRATS = [
    strat(
        "MVO",
        "Mean-variance optimization",
        js(
            "<p><strong>What it is.</strong> Classic Markowitz on the Black-Litterman posterior: maximize expected return minus a variance penalty, long-only, 5% cap.</p>"
        )
        + "+"
        + eq(r"\max_w\; w^\top \mu_{BL} - \tfrac{\delta}{2} w^\top \Sigma w")
        + "+"
        + sk(
            [
                (r"\mu_{BL}", "posterior mean of expected returns"),
                (r"\Sigma", "asset covariance (weekly)"),
                (r"\delta", "risk aversion (2.5)"),
                ("w", "portfolio weights"),
            ]
        )
        + "+"
        + js(
            "<p><strong>How LLM views affect it.</strong> MVO only cares about the posterior mean tilt. Because I center the LLM view on the Q0 posterior, a rating of 0 leaves MVO identical to Q0. Directional ratings move weights; confidence alone does not. In practice the weekly tilts are small, so MVO moves, but not dramatically, unless the LLM ranks are strong.</p>"
        ),
    ),
    strat(
        "Mean-CVaR",
        "Mean / conditional value-at-risk",
        js(
            "<p><strong>What it is.</strong> Rockafellar-Uryasev optimization on 10,000 return scenarios drawn from the posterior. It trades off expected return against expected loss in the worst 5% of scenarios "
            r"(\(\beta = 0.95\)). My calibrated risk weight is \(\lambda = 0.1\).</p>"
        )
        + "+"
        + eq(r"r_s = \mu_{BL} + \mathrm{chol}(\Sigma + M) z_s,\quad s=1\ldots 10000")
        + "+"
        + eq(
            r"\max_w\; w^\top \mu_{BL} - \lambda \Big[\zeta + \tfrac{1}{(1-\beta)S}\sum_s u_s\Big]\quad u_s \ge -r_s^\top w - \zeta,\; u_s \ge 0"
        )
        + "+"
        + sk(
            [
                ("M", "posterior covariance of the mean"),
                ("z_s", "shared standard-normal draws"),
                (r"\lambda", "tail-risk weight (0.1)"),
                (r"\zeta", "VaR auxiliary variable"),
                ("u_s", "excess loss in scenario s"),
            ]
        )
        + "+"
        + js(
            "<p><strong>How LLM views affect it.</strong> CVaR feels both the mean tilt and the posterior uncertainty through the scenario cloud. The tail term can dominate the small weekly view tilts, so view_shift is often modest: the book sits closer to a risk-aware allocation and only edges when the LLM signal is clear. That muted response is a property of the objective, not a bug, and it's part of what I'm measuring across strategies.</p>"
        ),
    ),
    strat(
        "Robust MVO",
        "Worst-case mean-variance",
        js(
            "<p><strong>What it is.</strong> MVO with an extra penalty on uncertainty in the posterior mean: the worst case inside a one-standard-deviation ellipsoid of "
            r"\(\mu\) (\(\kappa = 1\)).</p>"
        )
        + "+"
        + eq(
            r"\max_w\; w^\top \mu_{BL} - \kappa \|\mathrm{chol}(M)^\top w\|_2 - \tfrac{\delta}{2} w^\top \Sigma w"
        )
        + "+"
        + sk(
            [
                (r"\kappa", "ellipsoid radius (1.0)"),
                ("M", "uncertainty of the posterior mean"),
                (r"\mathrm{chol}(M)", "Cholesky factor of M"),
            ]
        )
        + "+"
        + js(
            "<p><strong>How LLM views affect it.</strong> Robust MVO reacts to direction <em>and</em> confidence. A tight rating range shrinks "
            r"\(\Omega_L\), shrinks \(M\), and can change weights even when the rating is 0. That's why I run conf-only controls for Robust: same uncertainty, no directional tilt. Building this taught me that \"the LLM was sure\" and \"the LLM was bullish\" are different channels for this strategy.</p>"
        ),
    ),
    strat(
        "Resampled MVO",
        "Averaged MVO under mean uncertainty",
        js(
            "<p><strong>What it is.</strong> Draw 200 noisy posterior means from "
            r"\(M\), solve MVO on each, and average the successful weight vectors. It is Michaud-style resampling of estimation error in the mean.</p>"
        )
        + "+"
        + eq(
            r"\mu_d = \mu_{BL} + \mathrm{chol}(M) z_d,\quad d=1\ldots 200\qquad w = \tfrac{1}{D}\sum_d \mathrm{MVO}(\mu_d)"
        )
        + "+"
        + sk(
            [
                ("z_d", "shared standard-normal draws"),
                ("D", "number of successful draws (target 200)"),
            ]
        )
        + "+"
        + js(
            "<p><strong>How LLM views affect it.</strong> Like Robust, Resampled feels confidence through "
            r"\(M\). Narrower LLM ranges tighten the cloud of \(\mu_d\) and change the average portfolio even without a directional rating. Conf-only exists here for the same reason. When views are wide and weak, Resampled stays closer to a diversified average; when views are sharp, the average concentrates more like steered MVO.</p>"
        ),
    ),
    strat(
        "Top-K",
        "Equal-weight the top posterior names",
        js(
            "<p><strong>What it is.</strong> Rank stocks by "
            r"\(\mu_{BL}\), take the top 20 (ties broken by ticker), and hold them at equal weight.</p>"
        )
        + "+"
        + eq(
            r"\mathcal{T} = \operatorname{top}_{20}(\mu_{BL}),\qquad w_i = \tfrac{1}{20}\ \text{for}\ i\in\mathcal{T},\ \ 0\ \text{otherwise}"
        )
        + "+"
        + sk(
            [
                (r"\mathcal{T}", "selected ticker set"),
                (r"\mu_{BL}", "posterior mean used for ranking"),
            ]
        )
        + "+"
        + js(
            "<p><strong>How LLM views affect it.</strong> Top-K only moves when a name crosses the top-20 boundary. Because "
            r"\(\mu_{BL}\) still includes the market-cap prior, high-prior names tend to sit in the book every week; the LLM shows up at the edge of the cut. Rating 0 again collapses to Q0 under my centering. Turnover can look jumpy even when active return is small.</p>"
        ),
    ),
    strat(
        "HRP",
        "Hierarchical risk parity (control)",
        js(
            "<p><strong>What it is.</strong> A forecast-free risk budget: correlation distance, single linkage clustering, recursive bisection, then the 5% cap. It never reads "
            r"\(\mu_{BL}\) or LLM views.</p><p><strong>How LLM views affect it.</strong> They don't. HRP is a floor for \"do any views help at all?\" If steered books can't beat HRP after costs, the LLM path isn't earning its complexity that week.</p>"
        ),
    ),
    strat(
        "Equal weight",
        "1/N (control)",
        js(
            "<p><strong>What it is.</strong> "
            r"\(w_i = 1/N\) on the week's investable universe, then the same 5% cap cleanup if needed.</p><p><strong>How LLM views affect it.</strong> They don't. Equal weight is the simplest no-view benchmark beside HRP.</p>"
        ),
    ),
]

METHOD = "+".join(
    [
        acc(
            "1 · Quant baseline score",
            js(
                "<p>I turn prices into a non-LLM score per stock. Momentum features are rank-averaged into "
                r"\(m\). Kronos samples 20 five-day paths; their mean return is \(k\) and their spread is \(s\).</p>"
            )
            + "+"
            + eq(
                r"M_{12\text{-}1} = \frac{P_{t-21}}{P_{t-252}} - 1,\quad M_3 = \frac{P_t}{P_{t-63}} - 1,\quad R_1 = -\Big(\frac{P_t}{P_{t-21}} - 1\Big)"
            )
            + "+"
            + eq(
                r"u(x) = \frac{\mathrm{rank}(x)}{N},\quad b = 0.5\,u(m) + 0.5\,u(k),\quad z_b = \frac{b - \overline{b}}{\mathrm{sd}(b)}"
            )
            + "+"
            + sk(
                [
                    ("P_t", "price at the cutoff"),
                    ("m", "combined momentum feature"),
                    ("k", "Kronos mean 5-day return"),
                    ("s", "Kronos path spread"),
                    ("b", "baseline score"),
                    ("z_b", "standardized baseline score"),
                    ("N", "number of investable stocks that week"),
                ]
            ),
        ),
        acc(
            "2 · Risk model and equilibrium prior",
            js(
                "<p>I estimate a Ledoit-Wolf covariance on about a year of daily returns and scale it to weekly. The Black-Litterman prior is the market-cap equilibrium portfolio.</p>"
            )
            + "+"
            + eq(
                r"\Sigma_{\mathrm{daily}} = (1-\alpha)S + \alpha \tfrac{\mathrm{tr}(S)}{N} I,\qquad \Sigma = 5\,\Sigma_{\mathrm{daily}}"
            )
            + "+"
            + eq(r"\pi = \delta \Sigma w_{\mathrm{mkt}},\qquad \delta = 2.5")
            + "+"
            + sk(
                [
                    ("S", "sample covariance of daily returns"),
                    (r"\alpha", "Ledoit-Wolf shrinkage intensity"),
                    (r"\Sigma", "weekly asset covariance"),
                    (r"\pi", "equilibrium expected-return prior"),
                    (r"w_{\mathrm{mkt}}", "market-cap weights"),
                    (r"\delta", "risk aversion"),
                ]
            ),
        ),
        acc(
            "3 · LLM rating → residual signal and confidence",
            js(
                "<p>The model returns integers "
                r"\(\mathrm{low}, \mathrm{likely}, \mathrm{high} \in [-5,5]\) with \(\mathrm{low} \le \mathrm{likely} \le \mathrm{high}\). "
                r"I residualize \(\mathrm{likely}\) on \(z_b\) so the LLM view is what the model adds beyond the baseline. The width sets confidence.</p>"
            )
            + "+"
            + eq(r"\mathrm{likely} = a + c\, z_b + e,\qquad z_L = \mathrm{standardize}(e)")
            + "+"
            + eq(
                r"w_i = \mathrm{high}_i - \mathrm{low}_i,\qquad c_i = \mathrm{clip}\big(1 - \tfrac{w_i}{10},\ 0.1,\ 1\big)"
            )
            + "+"
            + sk(
                [
                    ("z_L", "residual LLM signal"),
                    ("w_i", "rating width (uncertainty)"),
                    ("c_i", "confidence mapped from width"),
                    ("a, c", "regression intercept and slope on z_b"),
                    ("e", "residual"),
                ]
            ),
        ),
        acc(
            "4 · Build the Black-Litterman views",
            js(
                "<p>Both views are absolute views on every name "
                r"(\(P = I\)). The LLM view is centered on that week's Q0 posterior mean, so a rating of 0 does not invent a directional tilt. View strength is fixed at 0.02.</p>"
            )
            + "+"
            + eq(
                r"q_b = \pi + \mathrm{IC}_b\, \sigma \odot z_b,\qquad \Omega_{b,ii} = \tau \Sigma_{ii}\, \mathrm{clip}\big(\tfrac{s_i}{\mathrm{median}(s)}, 0.25, 4\big)"
            )
            + "+"
            + eq(
                r"q_L = \mu_{Q0} + \mathrm{IC}_L\, \sigma \odot z_L,\qquad \Omega_{L,ii} = \tau \Sigma_{ii} / c_i"
            )
            + "+"
            + eq(r"\mathrm{IC}_b = \mathrm{IC}_L = 0.02,\qquad \tau = 0.05")
            + "+"
            + sk(
                [
                    ("q_b", "baseline view vector"),
                    ("q_L", "LLM view vector"),
                    (r"\Omega_b", "baseline view uncertainty"),
                    (r"\Omega_L", "LLM view uncertainty"),
                    (r"\sigma", r"vector of asset volatilities (\(\sqrt{\mathrm{diag}(\Sigma)}\))"),
                    (r"\mu_{Q0}", "Q0 posterior mean for the week"),
                    (r"\tau", "prior uncertainty scalar"),
                ]
            ),
        ),
        acc(
            "5 · Black-Litterman posterior (one solve per source)",
            js(
                "<p>I stack the baseline and LLM views and solve once per source. Every strategy on that source reads the same "
                r"\(\mu_{BL}\) and \(M\).</p>"
            )
            + "+"
            + eq(
                r"P = \begin{bmatrix} I \\ I \end{bmatrix},\quad \Omega = \mathrm{diag}(\Omega_b, \Omega_L),\quad q = \begin{bmatrix} q_b \\ q_L \end{bmatrix}"
            )
            + "+"
            + eq(r"A = (\tau \Sigma)^{-1} + P^\top \Omega^{-1} P")
            + "+"
            + eq(
                r"\mu_{BL} = A^{-1}\big[(\tau \Sigma)^{-1} \pi + P^\top \Omega^{-1} q\big],\qquad M = A^{-1}"
            )
            + "+"
            + js(
                "<p>Q0 uses only the baseline view: "
                r"\(P = I\), \(q = q_b\), \(\Omega = \Omega_b\). If a source has no valid LLM view, I drop the LLM rows and that source's steered books become their Q0 weights.</p>"
            )
            + "+"
            + sk(
                [
                    (r"\mu_{BL}", "posterior mean of expected returns"),
                    ("M", "posterior covariance of the mean"),
                    ("A", "BL precision matrix"),
                    ("P", "pick matrix (absolute views)"),
                ]
            ),
        ),
        acc(
            "6 · Strategy solve → locked weights",
            js(
                "<p>Each strategy turns "
                r"\(\mu_{BL}\) (and, where relevant, \(M\) and \(\Sigma\)) into a weight vector under the same constraints:</p>"
            )
            + "+"
            + eq(r"\sum_i w_i = 1,\qquad 0 \le w_i \le 0.05")
            + "+"
            + js(
                r"<p>I record \(\mathrm{view\_shift} = \tfrac{1}{2}\sum_i |w_i - w_{Q0,i}|\) so I can see whether a strategy actually moved. Weights lock into <code>locked.json</code> before Monday 9am ET. The objective for each strategy is in the Strategies section.</p>"
            ),
        ),
        acc(
            "7 · Simulator: fills, marks, costs, stops",
            js(
                "<p>The next weekend's replay fills the locked targets at Monday's open using the append-only price ledger, then marks the book daily through the week.</p>"
            )
            + "+"
            + eq(r"\mathrm{cost} = 0.001 \sum_i |\mathrm{trade\_value}_i|")
            + "+"
            + eq(
                r"\text{sell next open if } P^{\mathrm{close}} \le 0.92\,\overline{P}_{\mathrm{cost}} \ \text{or}\ P^{\mathrm{close}} \ge 1.15\,\overline{P}_{\mathrm{cost}}"
            )
            + "+"
            + js(
                r"<p>Dividends and splits come from the corporate-actions feed. Rank IC for a source is the Spearman correlation between Friday's \(\mathrm{likely}\) ratings and the Monday-open to next-Monday-open return.</p>"
            )
            + "+"
            + sk(
                [
                    (r"\overline{P}_{\mathrm{cost}}", "average cost basis of the position"),
                    (r"\mathrm{trade\_value}_i", "signed notional traded in name i"),
                ]
            ),
        ),
        acc(
            "Full formula sheet",
            js("<p>Every equation the project uses, in one place.</p>")
            + "+"
            + "+".join(
                eq(t)
                for t in [
                    r"b = 0.5\,u(m)+0.5\,u(k),\quad z_b=\mathrm{std}(b),\quad z_L=\mathrm{std}(e),\quad e=\mathrm{likely}-\widehat{\mathrm{likely}}(z_b)",
                    r"\Sigma=5\,\Sigma_{\mathrm{daily}}^{\mathrm{LW}},\quad \pi=\delta\Sigma w_{\mathrm{mkt}}",
                    r"q_b=\pi+\mathrm{IC}_b\sigma\odot z_b,\quad q_L=\mu_{Q0}+\mathrm{IC}_L\sigma\odot z_L",
                    r"\Omega_{b,ii}=\tau\Sigma_{ii}\,\mathrm{clip}(s_i/\mathrm{median}(s),0.25,4),\quad \Omega_{L,ii}=\tau\Sigma_{ii}/c_i",
                    r"\mu_{BL}=A^{-1}[(\tau\Sigma)^{-1}\pi+P^\top\Omega^{-1}q],\quad M=A^{-1}",
                    r"\mathbf{MVO:}\ \max\ w^\top\mu_{BL}-\tfrac{\delta}{2}w^\top\Sigma w",
                    r"\mathbf{CVaR:}\ \max\ w^\top\mu_{BL}-\lambda\big[\zeta+\tfrac{1}{(1-\beta)S}\sum u_s\big]",
                    r"\mathbf{Robust:}\ \max\ w^\top\mu_{BL}-\kappa\|\mathrm{chol}(M)^\top w\|_2-\tfrac{\delta}{2}w^\top\Sigma w",
                    r"\mathbf{Resampled:}\ w=\mathrm{mean}_d\,\mathrm{MVO}(\mu_{BL}+\mathrm{chol}(M)z_d)",
                    r"\mathbf{Top\text{-}K:}\ w_i=1/20\ \text{on top 20 by}\ \mu_{BL}",
                    r"\mathrm{view\_shift}=\tfrac12\sum_i|w_i-w_{Q0,i}|,\quad \mathrm{cost}=0.001\sum_i|\mathrm{trade\_value}_i|",
                ]
            ),
        ),
    ]
)

# Load static preamble (questions, jobs, prompts meta, vStudy shell) from companion file
PREAMBLE = Path(__file__).with_name("_study_preamble.js").read_text(encoding="utf-8")
study = (
    PREAMBLE.replace("__STRATS__", ",\n".join(STRATS)).replace("__METHOD__", METHOD)
)


def load_prompt_bodies() -> dict[str, str]:
    base = (ROOT / "prompts" / "base_instructions.md").read_text(encoding="utf-8").strip()
    mapping = {
        "bare": None,
        "placebo": ROOT / "prompts" / "placebo" / "placebo_v2.md",
        "skills_1": ROOT / "prompts" / "skills" / "skills_1_v1.md",
        "skills_2": ROOT / "prompts" / "skills" / "skills_2_v2.md",
        "skills_3": ROOT / "prompts" / "skills" / "skills_3_v1.md",
        "skills_4": ROOT / "prompts" / "skills" / "skills_4_v1.md",
    }
    out: dict[str, str] = {}
    for pid, path in mapping.items():
        if path is None:
            out[pid] = base + "\n"
        else:
            out[pid] = base + "\n\n" + path.read_text(encoding="utf-8").strip() + "\n"
    return out


def ensure_page_html(text: str) -> str:
    if "def page_html(" in text:
        return text
    helper = '''
def page_html() -> str:
    """HTML page with prompt markdown bodies injected for the Study page."""
    repo = Path(__file__).resolve().parents[1]
    base = (repo / "prompts" / "base_instructions.md").read_text(encoding="utf-8").strip()
    files = {
        "bare": None,
        "placebo": repo / "prompts" / "placebo" / "placebo_v2.md",
        "skills_1": repo / "prompts" / "skills" / "skills_1_v1.md",
        "skills_2": repo / "prompts" / "skills" / "skills_2_v2.md",
        "skills_3": repo / "prompts" / "skills" / "skills_3_v1.md",
        "skills_4": repo / "prompts" / "skills" / "skills_4_v1.md",
    }
    bodies: dict[str, str] = {}
    for pid, path in files.items():
        if path is None:
            bodies[pid] = base + "\\n"
        else:
            extra = path.read_text(encoding="utf-8").strip()
            bodies[pid] = base + "\\n\\n" + extra + "\\n"
    return PAGE.replace("__STUDY_PROMPTS__", json.dumps(bodies, ensure_ascii=False))


'''
    # Fix newlines in helper: write with real Python newlines for concat
    helper = (
        "\ndef page_html() -> str:\n"
        '    """HTML page with prompt markdown bodies injected for the Study page."""\n'
        "    repo = Path(__file__).resolve().parents[1]\n"
        '    base = (repo / "prompts" / "base_instructions.md").read_text(encoding="utf-8").strip()\n'
        "    files = {\n"
        '        "bare": None,\n'
        '        "placebo": repo / "prompts" / "placebo" / "placebo_v2.md",\n'
        '        "skills_1": repo / "prompts" / "skills" / "skills_1_v1.md",\n'
        '        "skills_2": repo / "prompts" / "skills" / "skills_2_v2.md",\n'
        '        "skills_3": repo / "prompts" / "skills" / "skills_3_v1.md",\n'
        '        "skills_4": repo / "prompts" / "skills" / "skills_4_v1.md",\n'
        "    }\n"
        "    bodies: dict[str, str] = {}\n"
        "    for pid, path in files.items():\n"
        "        if path is None:\n"
        '            bodies[pid] = base + "\\n"\n'
        "        else:\n"
        '            extra = path.read_text(encoding="utf-8").strip()\n'
        '            bodies[pid] = base + "\\n\\n" + extra + "\\n"\n'
        '    return PAGE.replace("__STUDY_PROMPTS__", json.dumps(bodies, ensure_ascii=False))\n\n\n'
    )
    # The above still has the classic issue. Do it with chr(10):
    n = "\n"
    helper = n.join(
        [
            "",
            "def page_html() -> str:",
            '    """HTML page with prompt markdown bodies injected for the Study page."""',
            "    repo = Path(__file__).resolve().parents[1]",
            '    base = (repo / "prompts" / "base_instructions.md").read_text(encoding="utf-8").strip()',
            "    files = {",
            '        "bare": None,',
            '        "placebo": repo / "prompts" / "placebo" / "placebo_v2.md",',
            '        "skills_1": repo / "prompts" / "skills" / "skills_1_v1.md",',
            '        "skills_2": repo / "prompts" / "skills" / "skills_2_v2.md",',
            '        "skills_3": repo / "prompts" / "skills" / "skills_3_v1.md",',
            '        "skills_4": repo / "prompts" / "skills" / "skills_4_v1.md",',
            "    }",
            "    bodies: dict[str, str] = {}",
            "    for pid, path in files.items():",
            "        if path is None:",
            '            bodies[pid] = base + "\\n"',
            "        else:",
            '            extra = path.read_text(encoding="utf-8").strip()',
            '            bodies[pid] = base + "\\n\\n" + extra + "\\n"',
            '    return PAGE.replace("__STUDY_PROMPTS__", json.dumps(bodies, ensure_ascii=False))',
            "",
            "",
            "",
        ]
    )
    # Still wrong - Python source needs the two-char sequence \n in the string literal for bodies.
    # Correct lines:
    # bodies[pid] = base + "\n"
    # In the file we write, that is: quote backslash n quote
    helper = n.join(
        [
            "",
            "def page_html() -> str:",
            '    """HTML page with prompt markdown bodies injected for the Study page."""',
            "    repo = Path(__file__).resolve().parents[1]",
            '    base = (repo / "prompts" / "base_instructions.md").read_text(encoding="utf-8").strip()',
            "    files = {",
            '        "bare": None,',
            '        "placebo": repo / "prompts" / "placebo" / "placebo_v2.md",',
            '        "skills_1": repo / "prompts" / "skills" / "skills_1_v1.md",',
            '        "skills_2": repo / "prompts" / "skills" / "skills_2_v2.md",',
            '        "skills_3": repo / "prompts" / "skills" / "skills_3_v1.md",',
            '        "skills_4": repo / "prompts" / "skills" / "skills_4_v1.md",',
            "    }",
            "    bodies: dict[str, str] = {}",
            "    for pid, path in files.items():",
            "        if path is None:",
            "            bodies[pid] = base + chr(10)",
            "        else:",
            '            extra = path.read_text(encoding="utf-8").strip()',
            "            bodies[pid] = base + chr(10) + chr(10) + extra + chr(10)",
            '    return PAGE.replace("__STUDY_PROMPTS__", json.dumps(bodies, ensure_ascii=False))',
            "",
            "",
            "",
        ]
    )
    anchor = "\nclass PFInfo(TypedDict):"
    if anchor not in text:
        raise SystemExit("PFInfo anchor missing")
    text = text.replace(anchor, helper + "class PFInfo(TypedDict):", 1)
    text = text.replace(
        'self._send(PAGE.encode(), "text/html; charset=utf-8")',
        'self._send(page_html().encode(), "text/html; charset=utf-8")',
        1,
    )
    return text


def main() -> None:
    text = DASH.read_text(encoding="utf-8")
    start = text.index("/* ---------- The study (MS project brief) ---------- */")
    end = text.index("/* ---------- Overview ---------- */")
    text = text[:start] + study.rstrip() + "\n\n" + text[end:]
    text = ensure_page_html(text)
    if "__STUDY_PROMPTS__" not in text:
        raise SystemExit("missing __STUDY_PROMPTS__ placeholder")
    DASH.write_text(text, encoding="utf-8")
    # sanity: prompt bodies load
    bodies = load_prompt_bodies()
    print("spliced study section;", "prompts", {k: len(v) for k, v in bodies.items()})
    # verify eqBlock escaping sample
    m = re.search(r'eqBlock\("([^"]{20,60})', study)
    print("sample eqBlock:", m.group(0)[:80] if m else "none")


if __name__ == "__main__":
    main()
