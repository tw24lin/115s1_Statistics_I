import math
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="4.2 Binomial Distribution", page_icon="🪙", layout="wide")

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
BLUE, ORANGE, RED, GREEN, GREY = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#c7c7c7"


def sticky_slider(label, lo, hi, default, name, dep="", step=1):
    """
    A slider whose allowed range depends on OTHER widgets.
    It remembers the student's last value and clamps it into the new range,
    so moving one slider never crashes or silently resets another one.
    """
    mem_key = f"_mem_{name}"
    start = int(np.clip(st.session_state.get(mem_key, default), lo, hi))
    if lo >= hi:  # only one legal value -> nothing to slide
        st.markdown(f"{label} **{lo}** *(only possible value)*")
        st.session_state[mem_key] = lo
        return lo
    value = st.slider(label, lo, hi, start, step, key=f"{name}_{dep}")
    st.session_state[mem_key] = value
    return value


def binom_pmf(x, n, p):
    """b(x) = C(n, x) * p^x * q^(n-x)"""
    if x < 0 or x > n:
        return 0.0
    return math.comb(n, x) * (p ** x) * ((1 - p) ** (n - x))


def hyper_pmf(x, N, A, n):
    """h(x) = C(A, x) * C(N-A, n-x) / C(N, n).  Returns 0 for impossible x."""
    if x < 0 or x > A or n - x < 0 or n - x > N - A:
        return 0.0
    return math.comb(A, x) * math.comb(N - A, n - x) / math.comb(N, n)


def pick_event(question, xs, x):
    """Translate an English probability question into the list of x values it covers."""
    if question.startswith("exactly"):
        return [k for k in xs if k == x], "="
    if question.startswith("at most"):
        return [k for k in xs if k <= x], r"\le"
    if question.startswith("at least"):
        return [k for k in xs if k >= x], r"\ge"
    if question.startswith("less than"):
        return [k for k in xs if k < x], "<"
    return [k for k in xs if k > x], ">"


QUESTIONS = ["exactly x  (=)", "at most x  (≤)", "at least x  (≥)", "less than x  (<)", "more than x  (>)"]

# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
@st.cache_data
def generate_desk_data(n_days=250, n_trades=20, p_win=0.55, seed=42):
    """
    Simulates one year (250 days) of a trading desk that places 20 independent trades per day.
    Each trade is a Bernoulli trial: profitable (W) with probability 0.55, otherwise a loss (L).
    The random variable X = number of profitable trades in a day.
    """
    rng = np.random.default_rng(seed)
    wins = rng.random((n_days, n_trades)) < p_win
    df = pd.DataFrame({
        "Day": range(1, n_days + 1),
        "Trades_Placed_n": n_trades,
        "First_10_Trades": [" ".join("W" if w else "L" for w in row[:10]) + " ..." for row in wins],
        "x_Profitable_Trades": wins.sum(axis=1),
    })
    return df


df = generate_desk_data()

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("🪙 Intuition Engine: The Binomial Distribution")

st.success("""
**🎯 Core Objective:** Repeat the same win-or-lose trial a fixed number of times and count the wins.
That single recipe describes trades, loan defaults, coin flips and exam guesses.
You will see where every piece of the binomial formula comes from, reshape the distribution with two sliders,
and discover when the binomial can stand in for the hypergeometric.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (250 simulated days on a trading desk)", expanded=False):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(6), width='stretch', hide_index=True)
    with col2:
        st.markdown(f"""
        **Days simulated:** {len(df)}

        **Each day:** $n = 20$ independent trades

        **Each trade:** W (profit) with $p = 0.55$, L (loss) with $q = 0.45$

        **Random variable:** $X$ = number of profitable trades in a day

        **Average of x in the data:** {df['x_Profitable_Trades'].mean():.2f}
        """)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Bernoulli Trial & Binomial Experiment",
    "2. The Binomial Formula",
    "3. The Binomial Distribution",
    "4. Parameters, Mean & Std Dev",
    "5. Binomial as a Limit of Hypergeometric",
    "6. Key Terms 中英對照",
])

# ==========================================
# TAB 1: BERNOULLI TRIAL & BINOMIAL EXPERIMENT
# ==========================================
with tab1:
    st.header("1. From One Bernoulli Trial to a Binomial Experiment")
    st.info("💡 **Intuition:** A **Bernoulli trial** is the smallest possible experiment: one attempt, two outcomes (success or failure). "
            "A **binomial experiment** is simply the same Bernoulli trial repeated $n$ times under identical conditions, "
            "and the random variable $X$ counts how many successes you collected.")

    col_b1, col_b2 = st.columns([1, 1.7])
    with col_b1:
        st.markdown("### One trade = one Bernoulli trial")
        p1 = st.slider("Probability a trade is profitable ($p$):", 0.05, 0.95, 0.55, 0.05, key="bt_p")
        q1 = 1 - p1
        fig_bern = go.Figure(go.Bar(x=["Loss (failure)", "Profit (success)"], y=[q1, p1], marker_color=[GREY, GREEN],
                                    text=[f"q = {q1:.2f}", f"p = {p1:.2f}"], textposition="outside", width=0.5))
        fig_bern.update_layout(height=260, yaxis=dict(range=[0, 1.15], title="Probability"),
                               title="The whole distribution of ONE trial", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_bern, width='stretch', key="fig_bern")
        st.latex(r"p + q = 1")

        st.markdown("### Repeat it $n$ times")
        n1 = st.slider("Trades per day ($n$):", 1, 20, 10, key="bt_n")
        if st.button("🎲 Simulate 12 new days", key="bt_btn"):
            st.session_state["bt_seed"] = st.session_state.get("bt_seed", 0) + 1
        if n1 == 1:
            st.warning("With $n = 1$ each day **is** a single Bernoulli trial: $x$ can only be 0 or 1.")

    with col_b2:
        rng = np.random.default_rng(21 + st.session_state.get("bt_seed", 0))
        grid = (rng.random((12, n1)) < p1).astype(int)
        row_x = grid.sum(axis=1)
        fig_grid = go.Figure(go.Heatmap(
            z=grid, x=[f"{j + 1}" for j in range(n1)],
            y=[f"Day {i + 1}   →   x = {row_x[i]}" for i in range(12)],
            text=np.where(grid == 1, "W", "L"), texttemplate="%{text}", textfont=dict(color="white"),
            colorscale=[[0, GREY], [1, GREEN]], zmin=0, zmax=1, showscale=False, xgap=3, ygap=3, hoverinfo="skip",
        ))
        fig_grid.update_layout(title="12 simulated days. Each row is one binomial experiment; x counts the green cells in the row.",
                               title_font_size=13, height=470, xaxis=dict(title="Trade number (trial)", type="category"),
                               yaxis=dict(autorange="reversed"), margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_grid, width='stretch', key="fig_grid")
        st.caption(f"Every row had the same number of trials and the same $p$, yet $x$ differs from day to day. "
                   f"That variation is what the binomial distribution describes. Here $x$ averaged {row_x.mean():.1f}; "
                   f"theory says $np$ = {n1 * p1:.1f}.")

    st.markdown("---")
    st.markdown("### Is it a binomial experiment? Check the characteristics")
    CASES = {
        "A desk places 20 independent trades; each is profitable with probability 0.55. Count the profitable trades.":
            ([True, True, True, True], "**Binomial.** Every characteristic holds: $X \\sim B(20, 0.55)$."),
        "An auditor pulls 8 files from a cabinet of 50 loans without putting them back. Count the bad loans.":
            ([True, True, True, False], "**Not binomial.** Without replacement the probability changes after every pull, so the trials are not independent. This is **hypergeometric** (4.1)."),
        "A sales rep keeps calling prospects until the first sale. Count the calls.":
            ([False, True, True, True], "**Not binomial.** There is no fixed number of trials; you stop at the first success. This is **geometric** (4.3)."),
        "A desk places 20 trades and records the profit of each one in dollars.":
            ([True, False, False, True], "**Not binomial.** A dollar profit has many possible values, not just success/failure, and we are not counting successes."),
        "A trader on a losing streak takes bigger risks, so the chance of profit falls after every loss. Count profits in 20 trades.":
            ([True, True, True, False], "**Not binomial.** $p$ is not the same on every trial; each trade depends on the ones before it."),
    }
    case = st.radio("Pick a situation:", list(CASES), key="bt_case")
    checks, verdict = CASES[case]
    rules = [
        "1. A fixed number of trials, n",
        "2. The random variable X = number of successes is discrete",
        "3. Only two outcomes per trial: success (p) or failure (q)",
        "4. Trials are independent with the same p every time (think: drawing WITH replacement)",
    ]
    col_r1, col_r2 = st.columns([1.3, 1])
    with col_r1:
        st.dataframe(pd.DataFrame({"Characteristic": rules, "Holds?": ["✅ Yes" if c else "❌ No" for c in checks]}),
                     width='stretch', hide_index=True)
    with col_r2:
        if all(checks):
            st.success(verdict)
        else:
            st.error(verdict)
        st.caption("An experiment with characteristics 3 and 4 and $n = 1$ is a Bernoulli trial.")

# ==========================================
# TAB 2: THE BINOMIAL FORMULA
# ==========================================
with tab2:
    st.header("2. Where the Binomial Formula Comes From")
    st.info("💡 **Intuition:** The formula has two jobs. **Job 1:** find the probability of *one particular* sequence with $x$ wins "
            "(multiply $p$ for each win and $q$ for each loss, because trials are independent). "
            "**Job 2:** count how many different sequences have $x$ wins (the combinational formula). Then multiply.")
    st.latex(r"b(x) = P(X = x) = \underbrace{\binom{n}{x}}_{\text{how many sequences}} \; \underbrace{p^{x}\, q^{\,n-x}}_{\text{probability of each one}}")

    col_f1, col_f2 = st.columns([1, 1.5])
    with col_f1:
        n2 = st.slider("Number of trades ($n$):", 1, 20, 5, key="bf_n")
        p2 = st.slider("Probability a trade is profitable ($p$):", 0.05, 0.95, 0.55, 0.05, key="bf_p")
        x2 = sticky_slider("Number of profitable trades wanted ($x$):", 0, n2, 2, "bf_x", dep=n2)
        q2 = 1 - p2

        one_seq = (p2 ** x2) * (q2 ** (n2 - x2))
        n_seq = math.comb(n2, x2)
        prob2 = n_seq * one_seq

        st.markdown("### Job 1: one specific sequence")
        example_seq = ["W"] * x2 + ["L"] * (n2 - x2)
        st.markdown("For example: " + " ".join(f"`{c}`" for c in example_seq))
        chain = r" \times ".join([f"{p2:.2f}"] * x2 + [f"{q2:.2f}"] * (n2 - x2)) if n2 <= 8 else rf"{p2:.2f}^{{{x2}}} \times {q2:.2f}^{{{n2 - x2}}}"
        st.latex(chain + rf" = {p2:.2f}^{{{x2}}} \times {q2:.2f}^{{{n2 - x2}}} = {one_seq:.5f}")

        st.markdown("### Job 2: how many such sequences?")
        st.latex(rf"\binom{{{n2}}}{{{x2}}} = {n_seq:,}")

        st.markdown("### Multiply")
        st.latex(rf"P(X = {x2}) = {n_seq:,} \times {one_seq:.5f} = \mathbf{{{prob2:.4f}}}")

    with col_f2:
        if n_seq <= 21:
            rows = []
            for pos in combinations(range(n2), x2):
                seq = ["W" if i in pos else "L" for i in range(n2)]
                rows.append({"Sequence": " ".join(seq), "Wins": x2, "Probability of this sequence": f"{one_seq:.5f}"})
            st.markdown(f"**All {n_seq} sequences with exactly {x2} profitable trade(s):**")
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True, height=min(38 * (len(rows) + 1) + 3, 330))
            st.caption("Every row has the **same** probability, because multiplication does not care about order. "
                       "So instead of adding the column, we multiply one row by the number of rows.")
        else:
            st.markdown(f"**There are {n_seq:,} different sequences with exactly {x2} profitable trades.**")
            st.caption("Far too many to list, but each one has the same probability. This is exactly why the "
                       "combinational formula sits at the front of the binomial formula. Lower $n$ to 5 or 6 to see the full list.")

        xs = list(range(n2 + 1))
        pm = [binom_pmf(k, n2, p2) for k in xs]
        fig_bf = go.Figure(go.Bar(x=xs, y=pm, marker_color=[RED if k == x2 else GREY for k in xs],
                                  hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        fig_bf.update_layout(title="Repeat the two jobs for every x and you get the whole distribution", height=300,
                             xaxis=dict(title="x = number of profitable trades", dtick=1), yaxis_title="P(X = x)",
                             margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_bf, width='stretch', key="fig_bf")

# ==========================================
# TAB 3: THE BINOMIAL DISTRIBUTION
# ==========================================
with tab3:
    st.header("3. The Binomial Probability Distribution")
    st.info("💡 **Intuition:** The distribution is a hill of bars. **$n$** decides how wide the hill is, **$p$** decides where its peak sits "
            "and which way it leans. Probability questions in English (\"at least\", \"more than\") are just instructions about **which bars to add**.")
    st.latex(r"X \sim B(n, p)")

    SCEN3 = {
        "Trading desk: win 15 of 20 trades (p = 0.55)": (20, 0.55, 15, 0),
        "Weighted coin: more than 3 heads in 5 flips (p = 0.25)": (5, 0.25, 3, 4),
        "Homework: at least 40 of 50 students on time (p = 0.70)": (50, 0.70, 40, 2),
        "Loan book: at most 2 defaults among 30 loans (p = 0.10)": (30, 0.10, 2, 1),
    }
    col_d1, col_d2 = st.columns([1, 1.7])
    with col_d1:
        scen3 = st.selectbox("Choose a scenario:", list(SCEN3), key="bd_scen")
        d_n, d_p, d_x, d_q = SCEN3[scen3]
        tag3 = scen3[:6]
        n3 = st.slider("Number of trials ($n$):", 1, 100, d_n, key=f"bd_n_{tag3}")
        p3 = st.slider("Probability of success on each trial ($p$):", 0.01, 0.99, d_p, 0.01, key=f"bd_p_{tag3}")
        x3 = sticky_slider("Value of $x$ in the question:", 0, n3, d_x, f"bd_x_{tag3}", dep=n3)
        q3 = st.radio("Probability question:", QUESTIONS, index=d_q, key=f"bd_q_{tag3}")

        xs3 = list(range(n3 + 1))
        pm3 = [binom_pmf(k, n3, p3) for k in xs3]
        sel3, sym3 = pick_event(q3, xs3, x3)
        ans3 = sum(pm3[k] for k in sel3)

        st.latex(rf"P(X {sym3} {x3}) = \mathbf{{{ans3:.4f}}}")
        if 1 < len(sel3) <= 6:
            st.latex("= " + " + ".join(f"{pm3[k]:.4f}" for k in sel3))
            st.markdown("The values of $x$ cannot happen together, so the addition rule lets us add the red bars.")
        elif len(sel3) > 6:
            st.markdown(f"That is the sum of **{len(sel3)} bars** (from $x = {sel3[0]}$ to $x = {sel3[-1]}$). "
                        f"Shortcut: add the {len(xs3) - len(sel3)} grey bars and subtract from 1: "
                        f"$1 - {1 - ans3:.4f} = {ans3:.4f}$.")
        elif len(sel3) == 0:
            st.markdown("No possible value of $x$ satisfies this, so the probability is 0.")

    with col_d2:
        fig_bd = go.Figure(go.Bar(x=xs3, y=pm3, marker_color=[RED if k in sel3 else GREY for k in xs3],
                                  hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        fig_bd.update_layout(title=f"B({n3}, {p3:.2f}): red bars answer your question", height=400,
                             xaxis=dict(title="x = number of successes", dtick=1 if n3 <= 30 else None),
                             yaxis_title="P(X = x)", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_bd, width='stretch', key="fig_bd")

        if abs(p3 - 0.5) < 1e-9:
            st.success("**Shape: symmetric.** With $p = 0.5$ success and failure are equally likely, so the hill has no reason to lean.")
        elif p3 < 0.5:
            st.warning(f"**Shape: skewed right** (long tail toward large $x$). Because $p = {p3:.2f} < 0.5$, successes are the rarer outcome, "
                       "so most of the probability piles up at small $x$.")
        else:
            st.warning(f"**Shape: skewed left** (long tail toward small $x$). Because $p = {p3:.2f} > 0.5$, successes are the common outcome, "
                       "so most of the probability piles up at large $x$.")
        st.caption("Keep $p$ away from 0.5 and increase $n$: the lean becomes harder and harder to see. "
                   "Remember that for a later chapter.")

# ==========================================
# TAB 4: PARAMETERS, MEAN & STANDARD DEVIATION
# ==========================================
with tab4:
    st.header("4. Parameters, Mean and Standard Deviation")
    st.info("💡 **Intuition:** You do not need the whole table of probabilities to describe a binomial distribution. "
            "Once the number of trials $n$ is fixed, the single parameter $p$ tells you everything: "
            "where the hill is centred ($\\mu$) and how wide it is ($\\sigma$).")
    cA, cB, cC = st.columns(3)
    cA.latex(r"\mu = np")
    cB.latex(r"\sigma^2 = npq")
    cC.latex(r"\sigma = \sqrt{npq}")

    col_m1, col_m2 = st.columns([1, 1.7])
    with col_m1:
        n4 = st.slider("Number of trials ($n$):", 1, 100, 20, key="bm_n")
        p4 = st.slider("Probability of success ($p$):", 0.01, 0.99, 0.55, 0.01, key="bm_p")
        q4 = 1 - p4
        mu4, sd4 = n4 * p4, math.sqrt(n4 * p4 * q4)

        st.latex(rf"\mu = {n4} \times {p4:.2f} = \mathbf{{{mu4:.2f}}}")
        st.latex(rf"\sigma = \sqrt{{{n4} \times {p4:.2f} \times {q4:.2f}}} = \mathbf{{{sd4:.2f}}}")
        st.markdown(f"**In words:** over many days of {n4} trades, the desk averages **{mu4:.2f}** profitable trades, "
                    f"and a typical day lands about **{sd4:.2f}** away from that average.")

        xs4 = list(range(n4 + 1))
        pm4 = [binom_pmf(k, n4, p4) for k in xs4]
        within = sum(pm4[k] for k in xs4 if mu4 - sd4 <= k <= mu4 + sd4)
        st.metric("Probability of landing within 1 standard deviation of the mean", f"{within:.1%}")

        st.markdown("### Do real results agree?")
        days4 = st.select_slider("Days simulated:", [5, 20, 100, 500, 5000, 50000], value=20, key="bm_days")
        if st.button("🎲 Simulate again", key="bm_btn"):
            st.session_state["bm_seed"] = st.session_state.get("bm_seed", 0) + 1
        rng = np.random.default_rng(31 + st.session_state.get("bm_seed", 0))
        sim4 = rng.binomial(n4, p4, size=days4)
        s1, s2 = st.columns(2)
        s1.metric("Average x in the simulation", f"{sim4.mean():.2f}", f"{sim4.mean() - mu4:+.2f} vs μ", delta_color="off")
        s2.metric("Std dev of x in the simulation", f"{sim4.std():.2f}", f"{sim4.std() - sd4:+.2f} vs σ", delta_color="off")

    with col_m2:
        emp4 = [(sim4 == k).mean() for k in xs4]
        fig_bm = go.Figure()
        fig_bm.add_vrect(x0=mu4 - sd4, x1=mu4 + sd4, fillcolor=ORANGE, opacity=0.18, line_width=0,
                         annotation_text="μ ± σ", annotation_position="top left")
        fig_bm.add_trace(go.Bar(x=xs4, y=pm4, name="Binomial formula", marker_color=BLUE))
        fig_bm.add_trace(go.Scatter(x=xs4, y=emp4, name=f"Share of {days4:,} simulated days", mode="markers",
                                    marker=dict(color="black", size=9, symbol="diamond")))
        fig_bm.add_vline(x=mu4, line_dash="dash", line_color="black", annotation_text=f"μ = {mu4:.2f}")
        fig_bm.update_layout(title="Centre (dashed line) and typical spread (shaded band)", height=360,
                             xaxis=dict(title="x = number of successes", dtick=1 if n4 <= 30 else None), yaxis_title="P(X = x)",
                             legend=dict(orientation="h", y=1.14), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_bm, width='stretch', key="fig_bm")

        ps = np.linspace(0, 1, 101)
        fig_sd = go.Figure()
        fig_sd.add_trace(go.Scatter(x=ps, y=np.sqrt(n4 * ps * (1 - ps)), mode="lines", line_color=BLUE, name="σ for every possible p"))
        fig_sd.add_trace(go.Scatter(x=[p4], y=[sd4], mode="markers", marker=dict(color=RED, size=14), name="your p"))
        fig_sd.update_layout(title=f"How uncertain is the count? σ as p changes (n = {n4})", height=260,
                             xaxis_title="p", yaxis_title="σ", legend=dict(orientation="h", y=1.2),
                             margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_sd, width='stretch', key="fig_sd")
        st.caption("The spread is largest at $p = 0.5$, where each trial is a pure coin flip, and shrinks to zero at $p = 0$ or $p = 1$, "
                   "where every trial is a sure thing and there is nothing left to be uncertain about.")

# ==========================================
# TAB 5: BINOMIAL AS LIMITING DISTRIBUTION OF HYPERGEOMETRIC
# ==========================================
with tab5:
    st.header("5. The Binomial as the Limiting Distribution of the Hypergeometric")
    st.info("💡 **Intuition:** Sampling without replacement changes the odds after every draw, which breaks the binomial's independence rule. "
            "But if the population is **huge compared with the sample**, removing a few items barely changes what is left. "
            "The odds hardly move, and the simpler binomial gives almost the same answer. Rule of thumb: sample **less than 10%** of the population.")

    col_l1, col_l2 = st.columns([1, 1.7])
    with col_l1:
        st.markdown("An auditor samples loans **without replacement**. A fixed share of the loan book is non-performing.")
        share = st.slider("Share of non-performing loans in the book:", 0.10, 0.90, 0.20, 0.10, key="lim_share")
        n5 = st.slider("Files the auditor pulls ($n$):", 2, 20, 10, key="lim_n")
        N5 = st.select_slider("Size of the loan book ($N$):", [20, 30, 50, 100, 200, 500, 1000, 5000], value=20, key="lim_N")
        A5 = int(round(N5 * share))
        p5 = A5 / N5

        xs5 = list(range(n5 + 1))
        hy5 = [hyper_pmf(k, N5, A5, n5) for k in xs5]
        bi5 = [binom_pmf(k, n5, p5) for k in xs5]
        gap5 = max(abs(h - b) for h, b in zip(hy5, bi5))
        frac5 = n5 / N5

        m1, m2 = st.columns(2)
        m1.metric("Sample as % of population (n / N)", f"{frac5:.1%}")
        m2.metric("Largest gap between the two", f"{gap5:.4f}")

        st.markdown("**Exact (hypergeometric):**")
        st.latex(rf"h(x) = \frac{{\binom{{{A5}}}{{x}}\binom{{{N5 - A5}}}{{{n5}-x}}}}{{\binom{{{N5}}}{{{n5}}}}}")
        st.markdown("**Approximation (binomial) using** $p = A/N$:")
        st.latex(rf"b(x) = \binom{{{n5}}}{{x}}\,{p5:.2f}^{{x}}\,{1 - p5:.2f}^{{\,{n5}-x}}")

        if frac5 < 0.10:
            st.success(f"**n is {frac5:.1%} of N, below 10%.** The binomial is a safe stand-in for the hypergeometric here.")
        else:
            st.error(f"**n is {frac5:.1%} of N, not below 10%.** Each file removed changes the odds noticeably. Use the hypergeometric.")

    with col_l2:
        fig_lim = go.Figure()
        fig_lim.add_trace(go.Bar(x=xs5, y=hy5, name="Hypergeometric (exact, no replacement)", marker_color=RED))
        fig_lim.add_trace(go.Bar(x=xs5, y=bi5, name="Binomial (pretends p never changes)", marker_color=BLUE))
        fig_lim.update_layout(barmode="group", height=340, title="Slide N upward and watch the two sets of bars merge",
                              xaxis=dict(title="x = non-performing loans in the sample", dtick=1), yaxis_title="P(X = x)",
                              legend=dict(orientation="h", y=1.14), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_lim, width='stretch', key="fig_lim")

        # How far can the probability of a bad loan drift during the sample?
        pulls = list(range(1, n5 + 1))
        hi_band = [min(1.0, A5 / (N5 - (k - 1))) for k in pulls]                # every earlier pull was a good loan
        lo_band = [max(0.0, (A5 - (k - 1)) / (N5 - (k - 1))) for k in pulls]    # every earlier pull was a bad loan
        fig_band = go.Figure()
        fig_band.add_trace(go.Scatter(x=pulls, y=hi_band, mode="lines", line=dict(color=RED, width=1), name="highest it could be"))
        fig_band.add_trace(go.Scatter(x=pulls, y=lo_band, mode="lines", line=dict(color=RED, width=1), fill="tonexty",
                                      fillcolor="rgba(214,39,40,0.25)", name="lowest it could be"))
        fig_band.add_hline(y=p5, line_dash="dash", line_color=BLUE, annotation_text=f"binomial assumes a constant p = {p5:.2f}")
        fig_band.update_layout(title="Why it works: possible range of P(next file is bad) during the sample", height=280,
                               xaxis=dict(title="Pull number", dtick=1), yaxis=dict(title="Probability", range=[0, 1]),
                               legend=dict(orientation="h", y=1.2), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_band, width='stretch', key="fig_band")
        st.caption("The red band shows how far the true probability can wander away from the dashed line as files are removed. "
                   "In a small book the band is wide. In a book of 5,000 loans it collapses onto the dashed line: "
                   "like drawing from six decks of cards instead of one, removing a few cards changes almost nothing.")

# ==========================================
# TAB 6: KEY TERMS (ENGLISH / 繁體中文)
# ==========================================
with tab6:
    st.header("6. Key Terms 中英對照")
    KEY_TERMS = [
        ("binomial distribution", "二項分配 / 二項分布"),
        ("binomial probability distribution", "二項機率分配 / 二項機率分布"),
        ("binomial experiment", "二項實驗"),
        ("Bernoulli trial", "白努利試驗(伯努利試驗)"),
        ("Bernoulli process", "白努利過程"),
        ("success / failure", "成功 / 失敗"),
        ("probability of success", "成功機率"),
        ("number of trials", "試驗次數"),
        ("binomial coefficient", "二項式係數"),
        ("parameter", "參數(母數)"),
        ("mean", "平均數"),
        ("variance", "變異數"),
        ("standard deviation", "標準差"),
        ("at least / at most", "至少 / 至多"),
        ("more than / less than", "多於 / 少於"),
        ("addition rule", "加法法則"),
        ("multiplication rule", "乘法法則"),
        ("mutually exclusive", "互斥"),
        ("independent", "獨立"),
        ("symmetric", "對稱"),
        ("skewed right / skewed left", "右偏 / 左偏"),
        ("limiting distribution", "極限分配 / 極限分布"),
        ("approximation", "近似"),
    ]
    st.dataframe(pd.DataFrame(KEY_TERMS, columns=["English", "繁體中文"]),
                 width='stretch', hide_index=True, height=38 * (len(KEY_TERMS) + 1) + 3)