import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="4.5 Chapter Review", page_icon="🧭", layout="wide")

# ==========================================
# CSS INJECTION
# ==========================================
st.markdown("""
<style>
    div[data-testid="stTabs"] button[role="tab"] {
        padding: 1.0rem 1.5rem !important;
    }
    div[data-testid="stTabs"] button[role="tab"] p {
        font-size: 1.1rem !important;
        font-weight: 800 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SHARED COLOURS & SMALL HELPERS
# ==========================================
BLUE, ORANGE, RED, GREEN, GREY, PURPLE = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#c7c7c7", "#9467bd"


def sticky_slider(label, lo, hi, default, name, dep="", step=1):
    """
    A slider whose allowed range depends on OTHER widgets.
    It remembers the student's last value and clamps it into the new range,
    so moving one slider never crashes or silently resets another one.
    """
    mem_key = f"_mem_{name}"
    start = int(np.clip(st.session_state.get(mem_key, default), lo, hi))
    if lo >= hi:
        st.markdown(f"{label} **{lo}** *(only possible value)*")
        st.session_state[mem_key] = lo
        return lo
    value = st.slider(label, lo, hi, start, step, key=f"{name}_{dep}")
    st.session_state[mem_key] = value
    return value


def log_comb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hyper_pmf(x, N, A, n):
    """h(x) = C(A, x) C(N-A, n-x) / C(N, n)"""
    if x < 0 or x > A or n - x < 0 or n - x > N - A:
        return 0.0
    return math.exp(log_comb(A, x) + log_comb(N - A, n - x) - log_comb(N, n))


def binom_pmf(x, n, p):
    """b(x) = C(n, x) p^x q^(n-x)"""
    if x < 0 or x > n:
        return 0.0
    if p <= 0:
        return 1.0 if x == 0 else 0.0
    if p >= 1:
        return 1.0 if x == n else 0.0
    return math.exp(log_comb(n, x) + x * math.log(p) + (n - x) * math.log(1 - p))


def geom_pmf(x, p, case=1):
    """Case I: (1-p)^(x-1) p for x = 1, 2, ...   Case II: (1-p)^x p for x = 0, 1, ..."""
    if case == 1:
        return ((1 - p) ** (x - 1)) * p if x >= 1 else 0.0
    return ((1 - p) ** x) * p if x >= 0 else 0.0


def pois_pmf(x, mu):
    """P(X = x) = mu^x e^(-mu) / x!"""
    if x < 0:
        return 0.0
    return math.exp(x * math.log(mu) - mu - math.lgamma(x + 1))


def dist_chart(xs, ps, title, xlab, key, mean=None, sd=None, emp=None, color=BLUE, height=340):
    """One bar chart used by every distribution tab: bars, optional mean line, μ ± σ band, simulated diamonds."""
    fig = go.Figure()
    if mean is not None and sd is not None:
        fig.add_vrect(x0=mean - sd, x1=mean + sd, fillcolor=ORANGE, opacity=0.15, line_width=0,
                      annotation_text="μ ± σ", annotation_position="top left")
    fig.add_trace(go.Bar(x=xs, y=ps, marker_color=color, name="Formula",
                         hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
    if emp is not None:
        fig.add_trace(go.Scatter(x=xs, y=emp, mode="markers", name="Desk data (52 weeks)",
                                 marker=dict(color="black", size=9, symbol="diamond")))
    if mean is not None:
        fig.add_vline(x=mean, line_dash="dash", line_color="black", annotation_text=f"μ = {mean:.2f}")
    fig.update_layout(title=title, height=height, xaxis=dict(title=xlab, dtick=1 if len(xs) <= 30 else None),
                      yaxis_title="P(X = x)", legend=dict(orientation="h", y=1.15), margin=dict(t=60, b=0, l=0, r=0))
    st.plotly_chart(fig, width='stretch', key=key)


# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
DESK = dict(N=50, A=10, n_audit=8, n_loans=20, p_default=0.10, p_sale=0.20, mu_alerts=3.0)


@st.cache_data
def generate_desk_data(weeks=52, seed=42):
    """
    One simulated year at a bank's credit-risk desk. Every week the desk records four discrete counts,
    each produced by a different experiment from this chapter.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Week": range(1, weeks + 1),
        "Bad_Loans_in_Audit_of_8": rng.hypergeometric(DESK["A"], DESK["N"] - DESK["A"], DESK["n_audit"], weeks),
        "Defaults_among_20_Loans": rng.binomial(DESK["n_loans"], DESK["p_default"], weeks),
        "Calls_until_First_Sale": rng.geometric(DESK["p_sale"], weeks),
        "Fraud_Alerts_on_Monday": rng.poisson(DESK["mu_alerts"], weeks),
    })


df = generate_desk_data()

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("🧭 Intuition Engine: Chapter 4 Review")

st.success("""
**🎯 Core Objective:** Four distributions, one desk. Each tab below revisits one section of the chapter with its experiment,
its formula and a live chart. Then the *Family Tree* shows how the distributions approximate one another, the *Formula Review*
puts everything on one sheet, and *Which Distribution?* walks you through the questions to ask before you pick a formula.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (one simulated year at a credit-risk desk)", expanded=False):
    col1, col2 = st.columns([2, 1.2])
    with col1:
        st.dataframe(df.head(6), width='stretch', hide_index=True)
    with col2:
        st.markdown(f"""
        Each column is a **discrete random variable**, one per section:

        * **Bad loans in audit:** pull 8 of 50 loan files (10 bad) **without replacement** → hypergeometric
        * **Defaults among 20 loans:** 20 independent loans, each defaults with $p = 0.10$ → binomial
        * **Calls until first sale:** call until the first sale, $p = 0.20$ per call → geometric
        * **Fraud alerts on Monday:** count alerts in one day, average 3 → Poisson
        """)

tabs = st.tabs([
    "Introduction: RV & PMF",
    "4.1 Hypergeometric",
    "4.2 Binomial",
    "4.3 Geometric",
    "4.4 Poisson",
    "Family Tree",
    "Formula Review",
    "Which Distribution?",
    "Key Terms 中英對照",
])

# ==========================================
# TAB 0: INTRODUCTION (RANDOM VARIABLE & PMF)
# ==========================================
with tabs[0]:
    st.header("Introduction: Random Variables and the PMF")
    st.info("💡 **Intuition:** A random variable $X$ is a rule, written in words, that turns each outcome into a number $x$. "
            "A PMF hands out 100% of the probability to the possible values of $x$. "
            "Every PMF in this chapter, from a simple table to the Poisson formula, must obey the same two rules.")
    c1, c2 = st.columns(2)
    c1.markdown("**Rule 1.** Each probability is between 0 and 1, inclusive.")
    c1.latex(r"0 \le P(x) \le 1")
    c2.markdown("**Rule 2.** The probabilities add up to exactly 1.")
    c2.latex(r"\sum P(x) = 1")

    col_i1, col_i2 = st.columns([1, 1.5])
    with col_i1:
        st.markdown("**Edit the table.** $X$ = the number of batches of muffins a bakery sells in a day. "
                    "Type new probabilities (or add rows) and check whether it is still a legal PMF.")
        start_tbl = pd.DataFrame({"x": [1, 2, 3, 4], "P(x)": [0.15, 0.35, 0.40, 0.10]})
        edited = st.data_editor(start_tbl, num_rows="dynamic", width='stretch', hide_index=True, key="in_editor")
        tbl = edited.dropna().copy()
        tbl["x"] = pd.to_numeric(tbl["x"], errors="coerce")
        tbl["P(x)"] = pd.to_numeric(tbl["P(x)"], errors="coerce")
        tbl = tbl.dropna().sort_values("x")

        rule1 = bool(((tbl["P(x)"] >= 0) & (tbl["P(x)"] <= 1)).all()) and len(tbl) > 0
        total = float(tbl["P(x)"].sum())
        rule2 = abs(total - 1) < 1e-9
        st.markdown(f"{'✅' if rule1 else '❌'} **Rule 1:** every value is between 0 and 1")
        st.markdown(f"{'✅' if rule2 else '❌'} **Rule 2:** the values add up to {total:.4f}")
        if rule1 and rule2:
            mean_i = float((tbl["x"] * tbl["P(x)"]).sum())
            st.success(f"**Legal PMF.** Mean: $\\mu = \\sum x\\,P(x) = {mean_i:.2f}$ batches per day.")
            st.markdown(f"**Example question:** $P(X > 1) = {float(tbl.loc[tbl['x'] > 1, 'P(x)'].sum()):.2f}$")
        else:
            st.error("**Not a PMF.** Fix the table so that both rules hold.")

    with col_i2:
        fig_in = go.Figure(go.Bar(x=tbl["x"], y=tbl["P(x)"], marker_color=BLUE if (rule1 and rule2) else RED,
                                  text=[f"{v:.2f}" for v in tbl["P(x)"]], textposition="outside"))
        fig_in.update_layout(title="Your PMF", height=320, xaxis=dict(title="x", dtick=1),
                             yaxis_title="P(x)", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_in, width='stretch', key="fig_in")
        st.markdown("**Notation reminder:** upper-case $X$ is the variable *in words* (\"the number of batches sold\"). "
                    "Lower-case $x$ is a value it takes (1, 2, 3 or 4). You only learn which $x$ happened after the day is over.")

# ==========================================
# TAB 1: 4.1 HYPERGEOMETRIC
# ==========================================
with tabs[1]:
    st.header("4.1 Hypergeometric Distribution")
    st.info("💡 **Intuition:** Draw from a **small, finite** group **without putting anything back**. "
            "Every item removed changes the chance for the next draw, so the draws are not independent.")
    col_h1, col_h2 = st.columns([1, 1.5])
    with col_h1:
        st.markdown("""
        **The experiment**
        1. You take samples from **two groups**.
        2. You care about one of them, the **group of interest**.
        3. You sample **without replacement** from the combined groups.
        4. Each pick is **not independent**.

        $X$ = the number of items from the group of interest in the sample.
        """)
        st.latex(r"h(x) = \frac{\binom{A}{x}\binom{N-A}{n-x}}{\binom{N}{n}}")
        st.latex(r"\mu = \frac{nA}{N}")
        N1 = st.slider("Population size $N$:", 10, 100, DESK["N"], key="rv_N")
        A1 = sticky_slider("Group of interest $A$:", 1, N1 - 1, DESK["A"], "rv_A", dep=N1)
        n1 = sticky_slider("Sample size $n$:", 1, N1 - 1, DESK["n_audit"], "rv_n", dep=N1)
        mean1 = n1 * A1 / N1
        sd1 = math.sqrt(n1 * (A1 / N1) * (1 - A1 / N1) * (N1 - n1) / (N1 - 1)) if N1 > 1 else 0.0
        st.latex(rf"\mu = \frac{{{n1} \times {A1}}}{{{N1}}} = \mathbf{{{mean1:.2f}}}")
        st.caption(f"Standard deviation (used in the homework): "
                   f"$\\sigma = \\sqrt{{n\\frac{{A}}{{N}}\\left(1-\\frac{{A}}{{N}}\\right)\\frac{{N-n}}{{N-1}}}} = {sd1:.3f}$")
    with col_h2:
        lo1, hi1 = max(0, n1 - (N1 - A1)), min(n1, A1)
        xs1 = list(range(0, n1 + 1))
        dist_chart(xs1, [hyper_pmf(k, N1, A1, n1) for k in xs1], f"Hypergeometric: N = {N1}, A = {A1}, n = {n1}",
                   "x = items from the group of interest", "fig_rv_h", mean1, sd1, color=PURPLE)
        st.caption(f"Possible values here: {lo1} to {hi1}. The sample cannot hold more than $A$ items of interest, "
                   f"and it must hold at least {lo1} if the other group has only {N1 - A1} items to fill {n1} places.")
        with st.expander("Check against the desk data (N = 50, A = 10, n = 8)"):
            xs = list(range(0, 9))
            dist_chart(xs, [hyper_pmf(k, 50, 10, 8) for k in xs], "Bad loans in the weekly audit", "x", "fig_rv_hd",
                       emp=[(df["Bad_Loans_in_Audit_of_8"] == k).mean() for k in xs], color=PURPLE, height=280)

# ==========================================
# TAB 2: 4.2 BINOMIAL
# ==========================================
with tabs[2]:
    st.header("4.2 Binomial Distribution")
    st.info("💡 **Intuition:** Repeat the **same** yes/no trial a **fixed** number of times and count the successes. "
            "Trials are independent, like drawing **with** replacement.")
    col_b1, col_b2 = st.columns([1, 1.5])
    with col_b1:
        st.markdown("""
        **The experiment**
        1. A **fixed number of trials**, $n$.
        2. Only **two outcomes** per trial: success ($p$) or failure ($q = 1 - p$).
        3. The $n$ trials are **independent** and repeated under identical conditions.

        $X$ = the number of successes in $n$ trials, $x = 0, 1, \\dots, n$.
        """)
        st.latex(r"X \sim B(n, p) \qquad P(X = x) = \binom{n}{x} p^{x} q^{\,n-x}")
        st.latex(r"\mu = np \qquad \sigma = \sqrt{npq}")
        n2 = st.slider("Number of trials $n$:", 1, 60, DESK["n_loans"], key="rv_bn")
        p2 = st.slider("Probability of success $p$:", 0.01, 0.99, DESK["p_default"], 0.01, key="rv_bp")
        mean2, sd2 = n2 * p2, math.sqrt(n2 * p2 * (1 - p2))
        st.latex(rf"\mu = {n2} \times {p2:.2f} = \mathbf{{{mean2:.2f}}} \qquad \sigma = \mathbf{{{sd2:.3f}}}")
    with col_b2:
        xs2 = list(range(0, n2 + 1))
        dist_chart(xs2, [binom_pmf(k, n2, p2) for k in xs2], f"X ~ B({n2}, {p2:.2f})", "x = number of successes",
                   "fig_rv_b", mean2, sd2)
        st.caption("Small $p$: the hill leans against the left wall (skewed right). $p = 0.5$: symmetric. Large $p$: skewed left.")
        with st.expander("Check against the desk data (n = 20, p = 0.10)"):
            xs = list(range(0, 11))
            dist_chart(xs, [binom_pmf(k, 20, 0.10) for k in xs], "Defaults among 20 loans", "x", "fig_rv_bd",
                       emp=[(df["Defaults_among_20_Loans"] == k).mean() for k in xs], height=280)

# ==========================================
# TAB 3: 4.3 GEOMETRIC
# ==========================================
with tabs[3]:
    st.header("4.3 Geometric Distribution")
    st.info("💡 **Intuition:** Keep repeating the same yes/no trial **until the first success**, then stop. "
            "What is random is *how long* it takes. The exponents in the formula simply count failures and successes.")
    col_g1, col_g2 = st.columns([1, 1.5])
    with col_g1:
        st.markdown("""
        **The experiment**
        1. One or more Bernoulli trials: all failures except the **last one, which is a success**.
        2. In theory the trials could go on forever; there must be at least one.
        3. $p$ and $q$ are the **same on every trial**.
        """)
        case3 = st.radio("Which random variable?", [
            "Case I: X = number of trials until the first success (success counted)",
            "Case II: X = number of failures before the first success (success not counted)",
        ], key="rv_gcase")
        p3 = st.slider("Probability of success $p$:", 0.05, 0.90, DESK["p_sale"], 0.05, key="rv_gp")
        q3 = 1 - p3
        sd3 = math.sqrt(q3) / p3
        if case3.startswith("Case I:"):
            st.latex(r"X \sim G(p) \qquad P(X = x) = (1-p)^{x-1} p, \quad x = 1, 2, \dots")
            st.latex(rf"\mu = \frac{{1}}{{p}} = \mathbf{{{1 / p3:.2f}}} \qquad \sigma = \sqrt{{\frac{{1-p}}{{p^2}}}} = \mathbf{{{sd3:.3f}}}")
            mean3, start3, c_num = 1 / p3, 1, 1
        else:
            st.latex(r"P(X = x) = (1-p)^{x} p, \quad x = 0, 1, 2, \dots")
            st.latex(rf"\mu = \frac{{1-p}}{{p}} = \mathbf{{{q3 / p3:.2f}}} \qquad \sigma = \sqrt{{\frac{{1-p}}{{p^2}}}} = \mathbf{{{sd3:.3f}}}")
            mean3, start3, c_num = q3 / p3, 0, 2
        st.caption("Memoryless: after any number of failures, the wait from now on has exactly the same distribution as a fresh start.")
    with col_g2:
        top3 = int(min(60, max(12, math.ceil(math.log(0.01) / math.log(q3)))))
        xs3 = list(range(start3, top3 + start3))
        dist_chart(xs3, [geom_pmf(k, p3, c_num) for k in xs3], f"Geometric, p = {p3:.2f} ({case3[:7].strip(':')})",
                   "x", "fig_rv_g", mean3, sd3, color=GREEN)
        st.caption(f"Every bar is the bar before it times $q = {q3:.2f}$: a geometric progression. "
                   "Switching between Case I and Case II slides the whole staircase one step sideways; the spread does not change.")
        with st.expander("Check against the desk data (p = 0.20, Case I)"):
            xs = list(range(1, 21))
            dist_chart(xs, [geom_pmf(k, 0.20) for k in xs], "Calls until the first sale", "x", "fig_rv_gd",
                       emp=[(df["Calls_until_First_Sale"] == k).mean() for k in xs], color=GREEN, height=280)

# ==========================================
# TAB 4: 4.4 POISSON
# ==========================================
with tabs[4]:
    st.header("4.4 Poisson Distribution")
    st.info("💡 **Intuition:** Count how many times an event happens in a fixed **interval** of time or space, "
            "when it happens at a known average rate and independently of the time since the last event. "
            "There is no fixed number of trials and no upper limit on the count.")
    col_p1, col_p2 = st.columns([1, 1.5])
    with col_p1:
        st.markdown("""
        **Assumptions**
        1. The rate μ is **unchanged** throughout the interval.
        2. **No simultaneous** successes.
        3. Different intervals are **independent**.
        """)
        st.latex(r"X \sim P(\mu) \qquad P(X = x) = \frac{\mu^{x} e^{-\mu}}{x!}, \quad x = 0, 1, 2, \dots")
        st.latex(r"\sigma^2 = \mu \qquad \sigma = \sqrt{\mu}")
        mu4 = st.slider("Average events per interval μ:", 0.5, 30.0, DESK["mu_alerts"], 0.5, key="rv_pmu")
        st.latex(rf"\sigma = \sqrt{{{mu4:g}}} = \mathbf{{{math.sqrt(mu4):.3f}}}")
        st.caption("Change the interval and μ changes with it: 3 alerts per day is 0.125 alerts per hour.")
    with col_p2:
        xs4 = list(range(0, int(max(10, mu4 + 5 * math.sqrt(mu4) + 3)) + 1))
        dist_chart(xs4, [pois_pmf(k, mu4) for k in xs4], f"X ~ P({mu4:g})", "x = events in the interval", "fig_rv_p",
                   mu4, math.sqrt(mu4), color=ORANGE)
        st.caption("The variance equals the mean: one number controls both the centre and the spread.")
        with st.expander("Check against the desk data (μ = 3)"):
            xs = list(range(0, 11))
            dist_chart(xs, [pois_pmf(k, 3.0) for k in xs], "Fraud alerts on Mondays", "x", "fig_rv_pd",
                       emp=[(df["Fraud_Alerts_on_Monday"] == k).mean() for k in xs], color=ORANGE, height=280)

# ==========================================
# TAB 5: FAMILY TREE (APPROXIMATIONS)
# ==========================================
with tabs[5]:
    st.header("Family Tree: Each Distribution Can Stand In for the One Before")
    st.info("💡 **Intuition:** The distributions are related. If the population is huge, removing a few items barely changes "
            "anything, so the **hypergeometric behaves like a binomial**. If the trials are many and each success is rare, "
            "the **binomial behaves like a Poisson** with $\\mu = np$.")
    st.markdown("**Hypergeometric** $(N, A, n)$ —[ $n/N < 10\\%$ , $p = A/N$ ]→ **Binomial** $(n, p)$ "
                "—[ $n$ large, $p$ small , $\\mu = np$ ]→ **Poisson** $(\\mu)$")

    col_f1, col_f2 = st.columns([1, 1.7])
    with col_f1:
        N5 = st.select_slider("Population size $N$ (loan book):", [40, 100, 500, 2000, 10000], value=100, key="ft_N")
        share5 = st.select_slider("Share of bad loans in the book $A/N$:", [0.01, 0.02, 0.05, 0.10, 0.20, 0.40], value=0.05, key="ft_share")
        n5 = st.slider("Sample size $n$ (files audited):", 5, 40, 30, key="ft_n")
        A5 = max(1, int(round(N5 * share5)))
        p5 = A5 / N5
        mu5 = n5 * p5
        xs5 = list(range(0, n5 + 1))
        hy5 = [hyper_pmf(k, N5, A5, n5) for k in xs5]
        bi5 = [binom_pmf(k, n5, p5) for k in xs5]
        po5 = [pois_pmf(k, mu5) for k in xs5]
        g_hb = max(abs(a - b) for a, b in zip(hy5, bi5))
        g_bp = max(abs(a - b) for a, b in zip(bi5, po5))
        st.metric("n / N", f"{n5 / N5:.1%}", "binomial OK" if n5 / N5 < 0.10 else "too large for the binomial", delta_color="off")
        st.metric("Largest gap: hypergeometric vs binomial", f"{g_hb:.4f}")
        st.metric("Largest gap: binomial vs Poisson", f"{g_bp:.4f}")
        st.caption("Try: N = 40 (the audit samples most of the book, so the hypergeometric is clearly narrower). "
                   "Then N = 10,000 and a share of 1%: all three lines lie on top of each other.")
    with col_f2:
        top5 = min(n5, int(mu5 + 5 * math.sqrt(mu5 + 1) + 3))
        fig_ft = go.Figure()
        fig_ft.add_trace(go.Bar(x=xs5[:top5 + 1], y=hy5[:top5 + 1], name=f"Hypergeometric ({N5}, {A5}, {n5})", marker_color=PURPLE))
        fig_ft.add_trace(go.Scatter(x=xs5[:top5 + 1], y=bi5[:top5 + 1], name=f"Binomial ({n5}, {p5:.3f})",
                                    mode="lines+markers", line=dict(color=BLUE, width=3)))
        fig_ft.add_trace(go.Scatter(x=xs5[:top5 + 1], y=po5[:top5 + 1], name=f"Poisson ({mu5:.2f})",
                                    mode="lines+markers", line=dict(color=ORANGE, width=3, dash="dot")))
        fig_ft.update_layout(title="Three distributions for the number of bad loans found", height=420,
                             xaxis=dict(title="x = bad loans in the sample", dtick=1), yaxis_title="Probability",
                             legend=dict(orientation="h", y=1.12), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_ft, width='stretch', key="fig_ft")

# ==========================================
# TAB 6: FORMULA REVIEW
# ==========================================
with tabs[6]:
    st.header("Formula Review: Everything on One Sheet")
    st.markdown(r"""
| | **Hypergeometric** | **Binomial** | **Geometric (Case I)** | **Geometric (Case II)** | **Poisson** |
|---|---|---|---|---|---|
| **Notation** | $h(x)$ | $X \sim B(n, p)$ | $X \sim G(p)$ | $X \sim G(p)$ | $X \sim P(\mu)$ |
| **X counts** | items of interest in the sample | successes in $n$ trials | trials until the first success | failures before the first success | occurrences in the interval |
| **Values of x** | $\max(0, n-N+A)$ to $\min(n, A)$ | $0, 1, \dots, n$ | $1, 2, 3, \dots$ | $0, 1, 2, \dots$ | $0, 1, 2, \dots$ |
| **PMF** | $\dfrac{\binom{A}{x}\binom{N-A}{n-x}}{\binom{N}{n}}$ | $\binom{n}{x}p^x q^{n-x}$ | $(1-p)^{x-1}p$ | $(1-p)^{x}p$ | $\dfrac{\mu^x e^{-\mu}}{x!}$ |
| **Mean** | $\dfrac{nA}{N}$ | $np$ | $\dfrac{1}{p}$ | $\dfrac{1-p}{p}$ | $\mu$ |
| **Std dev** | (homework) | $\sqrt{npq}$ | $\sqrt{\dfrac{1-p}{p^2}}$ | $\sqrt{\dfrac{1-p}{p^2}}$ | $\sqrt{\mu}$ |
| **Key condition** | without replacement; $p$ changes | fixed $n$; independent; same $p$ | stop at the first success; same $p$ | stop at the first success; same $p$ | known average rate; no fixed $n$ |
""")
    st.markdown("**Counting tool used inside two of these formulas:**")
    st.latex(r"\binom{n}{x} = {}_nC_x = \frac{n!}{x!\,(n-x)!} \qquad 0! = 1")
    st.markdown("**Two rules every PMF obeys:** $0 \\le P(x) \\le 1$ and $\\sum P(x) = 1$.")
    st.markdown("**Translating words into inequalities:** \"at least\" → $\\ge$ · \"at most\" → $\\le$ · "
                "\"more than\" → $>$ · \"fewer than\" → $<$. For open-ended tails use the complement: "
                "$P(X > a) = 1 - P(X \\le a)$.")

# ==========================================
# TAB 7: WHICH DISTRIBUTION? (DECISION GUIDE)
# ==========================================
with tabs[7]:
    st.header("Which Distribution? Ask These Questions in Order")
    st.info("💡 **Intuition:** Do not start from the formulas. Start from **what is being counted** and **how the data are collected**. "
            "Answer each question below; the guide narrows the choice step by step.")

    result = None
    q1 = st.radio("**Question 1.** What does your random variable count?", [
        "Successes in a fixed number of draws or trials",
        "How long it takes until the first success (trials or failures)",
        "Occurrences in an interval of time or space (there is no list of trials)",
        "Nothing named: I am given a table of probabilities",
    ], index=None, key="wd_q1")

    if q1 is not None and q1.startswith("Successes"):
        q2 = st.radio("**Question 2.** How are the items selected?", [
            "Without replacement from a finite group, so the chance changes after every draw",
            "With replacement, or independent trials with the same chance every time",
        ], index=None, key="wd_q2")
        if q2 is not None and q2.startswith("Without"):
            q3 = st.radio("**Question 3.** Is the sample less than 10% of the population?", [
                "No, the sample is a sizeable part of the population", "Yes, n is less than 10% of N"], index=None, key="wd_q3")
            if q3 is not None:
                result = ("Hypergeometric", r"h(x) = \frac{\binom{A}{x}\binom{N-A}{n-x}}{\binom{N}{n}}",
                          "" if q3.startswith("No") else "Because n < 10% of N, the **binomial** with p = A/N is a good approximation.")
        elif q2 is not None:
            q3b = st.radio("**Question 3.** Is n large and p small (rare successes)?", [
                "No", "Yes: many trials, each with a small chance of success"], index=None, key="wd_q3b")
            if q3b is not None:
                result = ("Binomial", r"X \sim B(n, p): \; P(X = x) = \binom{n}{x}p^x q^{n-x}",
                          "" if q3b == "No" else "Many trials and rare successes: the **Poisson** with μ = np is a good approximation.")
    elif q1 is not None and q1.startswith("How long"):
        q2g = st.radio("**Question 2.** Does X include the trial on which the success happens?", [
            "Yes: X = number of trials up to and including the first success",
            "No: X = number of failures before the first success",
        ], index=None, key="wd_q2g")
        if q2g is not None:
            q3g = st.radio("**Question 3.** Is the chance of success the same on every trial (no learning, no fatigue)?",
                           ["Yes", "No"], index=None, key="wd_q3g")
            if q3g == "No":
                result = ("None of this chapter's distributions", r"\text{The geometric needs a constant } p",
                          "If the chance changes from trial to trial, the geometric formula does not apply.")
            elif q3g == "Yes":
                result = (("Geometric, Case I", r"P(X = x) = (1-p)^{x-1}p, \quad \mu = \tfrac{1}{p}", "")
                          if q2g.startswith("Yes") else
                          ("Geometric, Case II", r"P(X = x) = (1-p)^{x}p, \quad \mu = \tfrac{1-p}{p}", ""))
    elif q1 is not None and q1.startswith("Occurrences"):
        q2p = st.radio("**Question 2.** Do the three Poisson assumptions hold (constant rate, no simultaneous events, independent intervals)?",
                       ["Yes", "No"], index=None, key="wd_q2p")
        if q2p == "Yes":
            result = ("Poisson", r"X \sim P(\mu): \; P(X = x) = \frac{\mu^x e^{-\mu}}{x!}",
                      "Remember to rescale μ to the interval in the question.")
        elif q2p == "No":
            result = ("None of this chapter's distributions", r"\text{The Poisson needs all three assumptions}",
                      "Counts with a changing rate, bundles of events or dependent intervals spread more widely than the Poisson allows.")
    elif q1 is not None:
        result = ("Use the given PMF table", r"P(X \in \text{event}) = \sum P(x), \qquad \mu = \sum x\,P(x)",
                  "Check the two PMF rules first; a missing value is 1 minus the others.")

    if result is not None:
        name, formula, note = result
        st.success(f"### ➜ {name}")
        st.latex(formula)
        if note:
            st.markdown(note)
    st.caption("Practise this skill on the Chapter 4 Practice page, where every question asks you to choose the distribution first.")

# ==========================================
# TAB 8: KEY TERMS (ENGLISH / 繁體中文 / MEANING)
# ==========================================
with tabs[8]:
    st.header("Key Terms 中英對照")
    KEY_TERMS = [
        ("random variable (RV)", "隨機變數", "A characteristic of interest, written in words with an upper-case letter (X); a lower-case x is one of its values, known only after the experiment."),
        ("probability distribution function (PDF) / probability mass function (PMF)", "機率分配函數 / 機率分布函數;機率質量函數",
         "A formula or table that gives the probability of every possible value of a discrete RV."),
        ("Bernoulli trial", "白努利試驗(伯努利試驗)", "One trial with only two outcomes, success or failure, with the same p every time."),
        ("binomial experiment", "二項實驗", "A fixed number n of independent Bernoulli trials under identical conditions."),
        ("binomial probability distribution", "二項機率分配 / 二項機率分布", "The distribution of X = number of successes in n trials; μ = np, σ = √(npq)."),
        ("geometric experiment", "幾何實驗", "Bernoulli trials repeated until the first success; could go on forever; p does not change."),
        ("geometric distribution", "幾何分配 / 幾何分布", "The distribution of X = trials until the first success (or failures before it); μ = 1/p (Case I)."),
        ("hypergeometric experiment", "超幾何實驗", "Sampling without replacement from two groups when only one group is of interest; picks are not independent."),
        ("hypergeometric probability", "超幾何機率", "The probability of x items of interest in the sample; the chance of success changes from draw to draw."),
        ("Poisson probability distribution", "卜瓦松機率分配 / 卜瓦松機率分布", "The distribution of X = number of occurrences in an interval at a known average rate μ; σ = √μ."),
        ("combination (n choose x)", "組合(n 取 x)", "The number of unordered groups of size x from n different items."),
        ("sampling with / without replacement", "放回抽樣 / 不放回抽樣", "Whether an item drawn is put back before the next draw."),
        ("memoryless", "無記憶性", "Past failures do not change the probability of future outcomes (geometric)."),
        ("approximation / limiting distribution", "近似 / 極限分配(極限分布)", "One distribution standing in for another under certain conditions (n/N < 10%; n large, p small)."),
    ]
    kt = pd.DataFrame(KEY_TERMS, columns=["English", "繁體中文", "Meaning"]).set_index("English")
    st.table(kt)
