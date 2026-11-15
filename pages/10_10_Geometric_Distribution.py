import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="4.3 Geometric Distribution", page_icon="📞", layout="wide")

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


def geom_pmf(x, p):
    """Case I: P(X = x) = (1-p)^(x-1) * p,  x = 1, 2, 3, ...  (x counts the trial of the first success)"""
    return ((1 - p) ** (x - 1)) * p if x >= 1 else 0.0


def chart_limit(p, lo=12, hi=60):
    """How many bars to draw: enough to hold about 99% of the probability, within sensible limits."""
    need = math.ceil(math.log(0.01) / math.log(1 - p))
    return int(min(hi, max(lo, need)))


# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
P_DATA = 0.20


@st.cache_data
def generate_call_data(n_days=1000, p=P_DATA, seed=42):
    """
    Simulates 1,000 days for a sales rep who cold-calls prospects until the FIRST sale, then stops.
    Each call is an independent Bernoulli trial with P(sale) = 0.20.
    """
    rng = np.random.default_rng(seed)
    calls = rng.geometric(p, size=n_days)  # number of the call on which the first sale happens
    df = pd.DataFrame({
        "Day": range(1, n_days + 1),
        "Call_Record": [("F " * min(c - 1, 12)).strip() + (" ... " if c - 1 > 12 else " ") + "S" for c in calls],
        "Calls_Until_First_Sale": calls,
        "Failures_Before_Sale": calls - 1,
    })
    df["Call_Record"] = df["Call_Record"].str.strip()
    return df


df = generate_call_data()

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("📞 Intuition Engine: The Geometric Distribution")

st.success("""
**🎯 Core Objective:** The binomial asks *"how many successes in a fixed number of tries?"*
The geometric turns the question around: *"how many tries until the first success?"*
You will watch waiting times pile up into a staircase of bars, find the single number that links every bar to the next,
and confront the strangest property of this distribution: it has no memory.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (1,000 simulated days of cold-calling)", expanded=False):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(6), width='stretch', hide_index=True)
    with col2:
        st.markdown(f"""
        **Days simulated:** {len(df):,}

        **Each call:** S (sale) with $p = {P_DATA:.2f}$, F (no sale) with $q = {1 - P_DATA:.2f}$

        **The rep stops at the first S.**

        **Average calls until first sale:** {df['Calls_Until_First_Sale'].mean():.2f}

        **Longest wait in the data:** {df['Calls_Until_First_Sale'].max()} calls
        """)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Geometric Experiment",
    "2. The Geometric Formula",
    "3. Constant Probability",
    "4. Memoryless",
    "5. Notation: Case I vs Case II",
    "6. Key Terms 中英對照",
])

# ==========================================
# TAB 1: GEOMETRIC EXPERIMENT CHARACTERISTICS
# ==========================================
with tab1:
    st.header("1. The Geometric Experiment and Its Characteristics")
    st.info("💡 **Intuition:** Keep repeating the same win-or-lose trial and **stop the moment you win**. "
            "Every run looks the same: failure, failure, ..., failure, success, STOP. "
            "The only thing that is random is **how long the run is**.")

    col_g1, col_g2 = st.columns([1, 1.7])
    with col_g1:
        p1 = st.slider("Probability a call ends in a sale ($p$):", 0.05, 0.90, 0.20, 0.05, key="ge_p")
        if st.button("🎲 Simulate 12 new days", key="ge_btn"):
            st.session_state["ge_seed"] = st.session_state.get("ge_seed", 0) + 1
        rng = np.random.default_rng(41 + st.session_state.get("ge_seed", 0))
        runs = rng.geometric(p1, size=12)

        st.markdown("### The characteristics")
        st.markdown("""
        1. **Repeat until the first success, then stop.** In theory the run could go on forever.
        2. **Trials are independent.** One call does not affect the next.
        3. **$p$ and $q$ are the same on every trial**, with $p + q = 1$.
        4. **$X$ = the number of the trial on which the first success occurs.**
        5. **$X$ is discrete:** 1, 2, 3, ... with no upper limit.
        """)
        st.markdown("### Binomial vs. geometric")
        st.dataframe(pd.DataFrame({
            "": ["What is fixed in advance?", "What is random?", "Values of x"],
            "Binomial": ["Number of trials, n", "Number of successes", "0, 1, ..., n"],
            "Geometric": ["Number of successes (exactly 1)", "Number of trials", "1, 2, 3, ... (no end)"],
        }), width='stretch', hide_index=True)

    with col_g2:
        cap = 25
        gx, gy, gt, gc = [], [], [], []
        fig_runs = go.Figure()
        for r, length in enumerate(runs, start=1):
            shown = min(int(length), cap)
            for t in range(1, shown + 1):
                last = (t == shown) and (length <= cap)
                gx.append(t)
                gy.append(r)
                gt.append("S" if last else "F")
                gc.append(GREEN if last else GREY)
            label = f"x = {length}" if length <= cap else f"… still going, x = {length}"
            fig_runs.add_annotation(x=shown + 0.8, y=r, text=f"<b>{label}</b>", showarrow=False, xanchor="left",
                                    font=dict(size=12))
        fig_runs.add_trace(go.Scatter(x=gx, y=gy, mode="markers+text", text=gt, textfont=dict(color="white", size=11),
                                      marker=dict(symbol="square", size=24, color=gc), hoverinfo="skip"))
        fig_runs.update_layout(title="12 simulated days: grey F = no sale, green S = first sale, then the rep stops",
                               title_font_size=13, height=480, showlegend=False,
                               xaxis=dict(title="Call number (trial)", range=[0, cap + 6], dtick=5),
                               yaxis=dict(title="Day", autorange="reversed", dtick=1),
                               margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_runs, width='stretch', key="fig_runs")
        st.caption(f"Average length of these 12 runs: {runs.mean():.1f} calls (theory: $1/p$ = {1 / p1:.1f}). "
                   "Lower $p$ and the grey runs get long and very uneven. Raise it and most days end after one or two calls.")

# ==========================================
# TAB 2: THE GEOMETRIC PMF FORMULA
# ==========================================
with tab2:
    st.header("2. The Geometric Probability Mass Function")
    st.info("💡 **Intuition:** For the first success to arrive on trial $x$, exactly one story must happen: "
            "you fail $x - 1$ times in a row, **then** you succeed. Trials are independent, so multiply.")
    st.latex(r"P(X = x) = \underbrace{(1-p)^{x-1}}_{x-1 \text{ failures first}} \; \underbrace{p}_{\text{then one success}} \qquad x = 1, 2, 3, \dots")

    col_f1, col_f2 = st.columns([1, 1.6])
    with col_f1:
        p2 = st.slider("Probability of success on each trial ($p$):", 0.02, 0.90, 0.20, 0.01, key="gf_p")
        q2 = 1 - p2
        x2 = st.slider("Trial number $x$:", 1, 30, 5, key="gf_x")
        question2 = st.radio("Probability question:", [
            "first success exactly on trial x  (=)",
            "it takes MORE than x trials  (>)",
            "it takes at least x trials  (≥)",
            "it takes LESS than x trials  (<)",
        ], key="gf_q")

        st.markdown("### The story, written as a product")
        if x2 <= 8:
            story = " ".join(["`F`"] * (x2 - 1) + ["`S`"])
            chain = r" \times ".join([f"{q2:.2f}"] * (x2 - 1) + [rf"\mathbf{{{p2:.2f}}}"])
        else:
            story = "`F` `F` `F` ... " + f"({x2 - 1} failures)" + " ... `S`"
            chain = rf"{q2:.2f}^{{{x2 - 1}}} \times \mathbf{{{p2:.2f}}}"
        st.markdown(story)
        st.latex(rf"P(X = {x2}) = {chain} = \mathbf{{{geom_pmf(x2, p2):.4f}}}")

        kmax = chart_limit(p2, lo=max(12, x2 + 2))
        xs2 = list(range(1, kmax + 1))
        pm2 = [geom_pmf(k, p2) for k in xs2]

        if "(=)" in question2:
            sel2 = [x2]
        elif "(>)" in question2:
            sel2 = [k for k in xs2 if k > x2]
            st.markdown("### Shortcut for \"more than\"")
            st.latex(rf"P(X > {x2}) = (1-p)^{{{x2}}} = {q2:.2f}^{{{x2}}} = \mathbf{{{q2 ** x2:.4f}}}")
            st.markdown(f"There are infinitely many bars to the right, so we cannot add them one by one. But needing more than {x2} trials "
                        f"means just one thing: **the first {x2} trials all failed.**")
        elif "(≥)" in question2:
            sel2 = [k for k in xs2 if k >= x2]
            st.markdown("### Shortcut for \"at least\"")
            st.latex(rf"P(X \ge {x2}) = (1-p)^{{{x2 - 1}}} = {q2:.2f}^{{{x2 - 1}}} = \mathbf{{{q2 ** (x2 - 1):.4f}}}")
            st.markdown(f"Needing at least {x2} trials means **the first {x2 - 1} trials all failed.**")
        else:
            sel2 = [k for k in xs2 if k < x2]
            st.markdown("### Shortcut for \"less than\"")
            st.latex(rf"P(X < {x2}) = 1 - (1-p)^{{{x2 - 1}}} = 1 - {q2:.2f}^{{{x2 - 1}}} = \mathbf{{{1 - q2 ** (x2 - 1):.4f}}}")
            st.markdown(f"Success before trial {x2} is the opposite of **failing the first {x2 - 1} trials**, so subtract that from 1.")

    with col_f2:
        fig_gf = go.Figure(go.Bar(x=xs2, y=pm2, marker_color=[RED if k in sel2 else GREY for k in xs2],
                                  hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        fig_gf.update_layout(title="Red bars answer your question" + (" (the tail continues beyond the chart)" if "(>)" in question2 or "(≥)" in question2 else ""),
                             height=360, xaxis=dict(title="x = trial on which the first success occurs", dtick=1 if kmax <= 30 else 5),
                             yaxis_title="P(X = x)", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_gf, width='stretch', key="fig_gf")

        st.markdown("### Why is it called *geometric*? The common ratio")
        ratio_rows = [{"x": k, "P(X = x)": f"{geom_pmf(k, p2):.5f}",
                       "Divided by the bar before it": "" if k == 1 else f"{geom_pmf(k, p2) / geom_pmf(k - 1, p2):.2f}"}
                      for k in range(1, 7)]
        st.dataframe(pd.DataFrame(ratio_rows), width='stretch', hide_index=True)
        st.markdown(f"Every bar is the previous bar multiplied by the same number, $r = 1 - p = {q2:.2f}$. "
                    "Waiting one more trial simply costs one more failure. A sequence built by repeated multiplication is a "
                    "**geometric progression**, which gives the distribution its name. "
                    "The tallest bar is always $x = 1$, however small $p$ is.")

# ==========================================
# TAB 3: PROBABILITY OF A SUCCESS IS CONSTANT
# ==========================================
with tab3:
    st.header("3. The Probability of a Success Must Stay Constant")
    st.info("💡 **Intuition:** The geometric formula assumes the 20th attempt is exactly as likely to succeed as the 1st. "
            "For a coin that is obvious. For anything involving **skill, fatigue or learning** it may be false: "
            "a rep who improves with every call is not running a geometric experiment, and the formula will give wrong answers.")

    col_c1, col_c2 = st.columns([1, 1.7])
    with col_c1:
        p3 = st.slider("Probability of a sale on the FIRST call:", 0.05, 0.60, 0.20, 0.05, key="gc_p")
        learn = st.slider("Change in that probability after each failed call:", -0.02, 0.05, 0.00, 0.01, key="gc_learn",
                          help="Positive = the rep learns from each call. Negative = the rep gets tired or discouraged.")
        K3 = 20
        trials3 = list(range(1, K3 + 1))
        p_t = [float(np.clip(p3 + learn * (t - 1), 0.01, 0.99)) for t in trials3]

        # True distribution when p changes from trial to trial
        true_pmf, survive = [], 1.0
        for pt in p_t:
            true_pmf.append(survive * pt)
            survive *= (1 - pt)
        geo_pmf3 = [geom_pmf(t, p3) for t in trials3]

        mean_geo = 1 / p3
        gap3 = max(abs(a - b) for a, b in zip(true_pmf, geo_pmf3))
        st.metric("Largest error if you use the geometric formula anyway", f"{gap3:.4f}")

        if abs(learn) < 1e-9:
            st.success("**$p$ is constant.** The orange dots sit exactly on the bars: the geometric formula describes this rep perfectly. "
                       "The historical success rate is a fair guide to every future call.")
        elif learn > 0:
            st.error("**The rep is learning.** Later calls are more likely to succeed than the formula assumes, so long waits are "
                     "rarer than the geometric predicts. The geometric distribution cannot capture learning.")
        else:
            st.error("**The rep is tiring.** Later calls are less likely to succeed than the formula assumes, so long waits are "
                     "more common than the geometric predicts.")

    with col_c2:
        fig_pt = go.Figure()
        fig_pt.add_trace(go.Scatter(x=trials3, y=[p3] * K3, mode="lines", line=dict(color=GREY, width=3, dash="dash"),
                                    name="what the geometric assumes"))
        fig_pt.add_trace(go.Scatter(x=trials3, y=p_t, mode="lines+markers", line=dict(color=ORANGE, width=3), name="this rep"))
        fig_pt.update_layout(title="Probability of success on each call", height=250,
                             xaxis=dict(title="Call number", dtick=1), yaxis=dict(title="p on that call", range=[0, 1]),
                             legend=dict(orientation="h", y=1.25), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_pt, width='stretch', key="fig_pt")

        fig_gc = go.Figure()
        fig_gc.add_trace(go.Bar(x=trials3, y=geo_pmf3, name="Geometric formula", marker_color=GREY))
        fig_gc.add_trace(go.Scatter(x=trials3, y=true_pmf, name="What really happens for this rep", mode="lines+markers",
                                    line=dict(color=ORANGE, width=2), marker=dict(size=9)))
        fig_gc.update_layout(title="Distribution of the call on which the first sale arrives", height=320,
                             xaxis=dict(title="x = call of the first sale", dtick=1), yaxis_title="P(X = x)",
                             legend=dict(orientation="h", y=1.18), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_gc, width='stretch', key="fig_gc")
        st.caption("Test for yourself: in a true geometric distribution each bar is the same fraction of the one before. "
                   "Once $p$ drifts, that constant ratio is gone.")

# ==========================================
# TAB 4: MEMORYLESS
# ==========================================
with tab4:
    st.header("4. The Geometric Distribution Is \"Memoryless\"")
    st.info("💡 **Intuition:** The process does not know, and does not care, how long you have already been waiting. "
            "After 10 failures you are **not \"due\"** for a success. Your wait from this moment on looks exactly like the wait of someone who is just starting.")
    st.latex(r"P(X = k + x \mid X > k) = P(X = x) \qquad k = \text{number of failures already observed}")

    col_m1, col_m2 = st.columns([1, 1.7])
    with col_m1:
        p4 = st.slider("Probability of success on each trial ($p$):", 0.05, 0.60, 0.20, 0.05, key="gm_p")
        k4 = st.slider("Failures already suffered in a row ($k$):", 0, 15, 10, key="gm_k")
        x4 = st.slider("Additional trials from now ($x$):", 1, 10, 3, key="gm_x")
        q4 = 1 - p4

        st.markdown(f"**Question:** given {k4} straight failures, what is the chance the first success comes on the "
                    f"**{x4}{'st' if x4 == 1 else 'nd' if x4 == 2 else 'rd' if x4 == 3 else 'th'} trial from now**?")
        st.latex(rf"P(X = {k4 + x4} \mid X > {k4}) = \frac{{P(X = {k4 + x4})}}{{P(X > {k4})}}"
                 rf" = \frac{{{q4:.2f}^{{{k4 + x4 - 1}}} \times {p4:.2f}}}{{{q4:.2f}^{{{k4}}}}}")
        st.latex(rf"= {q4:.2f}^{{{x4 - 1}}} \times {p4:.2f} = \mathbf{{{geom_pmf(x4, p4):.4f}}} = P(X = {x4})")
        st.markdown(f"The ${q4:.2f}^{{{k4}}}$ for the past failures appears on the top **and** the bottom, so it cancels. "
                    "The past drops out of the answer completely.")

        # Check against simulated experience
        rng = np.random.default_rng(51)
        sims4 = rng.geometric(p4, size=200_000)
        survivors = sims4[sims4 > k4]
        st.markdown("### Check with 200,000 simulated reps")
        c1, c2 = st.columns(2)
        c1.metric(f"Reps who failed the first {k4} calls", f"{len(survivors):,}")
        c2.metric(f"Of those, first sale exactly {x4} call(s) later",
                  f"{(survivors == k4 + x4).mean():.4f}" if len(survivors) else "n/a")
        st.metric("Average ADDITIONAL calls those reps still needed",
                  f"{(survivors - k4).mean():.2f}" if len(survivors) else "n/a",
                  f"a brand-new rep expects 1/p = {1 / p4:.2f}", delta_color="off")

    with col_m2:
        J = 15
        js = list(range(1, J + 1))
        fresh = [geom_pmf(j, p4) for j in js]
        cond = [geom_pmf(k4 + j, p4) / (q4 ** k4) for j in js]

        # Top chart: the whole distribution with the ruled-out past greyed out
        full_x = list(range(1, k4 + J + 1))
        fig_full = go.Figure(go.Bar(x=full_x, y=[geom_pmf(t, p4) for t in full_x],
                                    marker_color=[GREY if t <= k4 else BLUE for t in full_x],
                                    hovertemplate="trial %{x}<br>P = %{y:.4f}<extra></extra>"))
        if k4 > 0:
            fig_full.add_vline(x=k4 + 0.5, line_dash="dash", line_color="black", annotation_text="you are here")
        fig_full.update_layout(title=f"Before starting: grey = the {k4} outcomes now ruled out, blue = what is still possible",
                               title_font_size=13, height=260, xaxis=dict(title="Trial of first success (counted from the very start)"),
                               yaxis_title="P(X = x)", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_full, width='stretch', key="fig_full")

        fig_mem = go.Figure()
        fig_mem.add_trace(go.Bar(x=js, y=fresh, name="A brand-new rep: P(X = x)", marker_color=GREY))
        fig_mem.add_trace(go.Bar(x=js, y=cond, name=f"After {k4} failures: P(X = {k4} + x | X > {k4})",
                                 marker_color=[RED if j == x4 else BLUE for j in js]))
        fig_mem.update_layout(barmode="group", height=320,
                              title="Blue bars, rescaled so they add to 1 again, and counted from NOW",
                              title_font_size=13, xaxis=dict(title="x = additional trials from now", dtick=1),
                              yaxis_title="Probability", legend=dict(orientation="h", y=1.2), margin=dict(t=70, b=0, l=0, r=0))
        st.plotly_chart(fig_mem, width='stretch', key="fig_mem")
        st.caption("The two sets of bars are identical for every $k$. Knowing that the grey outcomes did not happen removes them, "
                   "and the blue bars that remain have exactly the same staircase shape as the original. "
                   "A hitter with a 0.20 average who has gone 10 at-bats without a hit still has a 0.20 chance next time.")

# ==========================================
# TAB 5: NOTATION, CASE I AND CASE II
# ==========================================
with tab5:
    st.header("5. Notation and the Two Ways of Counting")
    st.info("💡 **Intuition:** One and the same run, for example F F F S, can be described by two different numbers: "
            "**4 trials** until the first success, or **3 failures** before it. "
            "Which one you call $X$ is your choice, but the formula, the starting value of $x$ and the mean all shift with that choice.")
    st.latex(r"X \sim G(p)")
    st.caption("Read: \"X is a random variable with a geometric distribution.\" The only parameter is $p$, the probability of a success on each trial.")

    SCEN5 = {
        "Cold calls: a sale on 20% of calls": (0.20, 4, "call", "sale"),
        "Quality control: 2% of components are defective, first defect is the 7th tested": (0.02, 7, "component tested", "defect"),
        "Survey: 1.5% answer yes, 9 people say no before the first yes": (0.015, 10, "person asked", "yes"),
        "Batting: average 0.320, first hit on the 3rd trip": (0.32, 3, "trip to bat", "hit"),
        "Dog show: 80% have the marking, 3 dogs reviewed before finding one": (0.80, 4, "dog reviewed", "match"),
    }
    scen5 = st.selectbox("Choose a scenario:", list(SCEN5), key="gn_scen")
    d_p, d_t, unit, succ = SCEN5[scen5]
    tag5 = scen5[:6]

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        p5 = st.slider("Probability of success on each trial ($p$):", 0.005, 0.95, d_p, 0.005, format="%.3f", key=f"gn_p_{tag5}")
    with col_s2:
        t5 = st.slider(f"The first {succ} happens on trial number:", 1, 60, d_t, key=f"gn_t_{tag5}")
    q5 = 1 - p5
    prob5 = geom_pmf(t5, p5)

    if t5 <= 12:
        st.markdown("**The run:** " + " ".join(["`F`"] * (t5 - 1) + ["`S`"]))
    else:
        st.markdown(f"**The run:** `F` `F` `F` ... ({t5 - 1} failures) ... `S`")

    mean1, mean2 = 1 / p5, q5 / p5
    sd5 = math.sqrt(q5 / p5 ** 2)
    kmax5 = chart_limit(p5, lo=max(12, t5 + 2))

    col_c1, col_c2 = st.columns(2)

    # ---------------- CASE I ----------------
    with col_c1:
        st.markdown("### CASE I: $X$ = the trial of the first success")
        st.markdown(f"Count **every** trial, including the successful one: $x = {t5}$. Possible values: $x = 1, 2, 3, \\dots$")
        st.latex(r"P(X = x) = (1-p)^{x-1}\,p")
        st.latex(rf"P(X = {t5}) = {q5:.3f}^{{{t5 - 1}}} \times {p5:.3f} = \mathbf{{{prob5:.4f}}}")
        st.latex(rf"\mu = \frac{{1}}{{p}} = \frac{{1}}{{{p5:.3f}}} = \mathbf{{{mean1:.2f}}}")
        st.latex(rf"\sigma = \sqrt{{\frac{{1-p}}{{p^2}}}} = \mathbf{{{sd5:.2f}}}")

        x_i = list(range(1, kmax5 + 1))
        fig_c1 = go.Figure(go.Bar(x=x_i, y=[geom_pmf(k, p5) for k in x_i],
                                  marker_color=[RED if k == t5 else BLUE for k in x_i],
                                  hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        fig_c1.add_vline(x=mean1, line_dash="dash", line_color="black", annotation_text=f"μ = {mean1:.2f}")
        fig_c1.update_layout(title="Case I: bars start at x = 1", height=300,
                             xaxis=dict(title="x = number of trials (including the success)", range=[-0.7, kmax5 + 0.7]),
                             yaxis_title="P(X = x)", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_c1, width='stretch', key="fig_c1")
        st.markdown(f"**Meaning of $\\mu$:** on average the first {succ} arrives on {unit} number {mean1:.2f}.")

    # ---------------- CASE II ----------------
    with col_c2:
        st.markdown("### CASE II: $X$ = the number of failures BEFORE the success")
        st.markdown(f"Count only the failures; leave the successful trial out: $x = {t5 - 1}$. Possible values: $x = 0, 1, 2, \\dots$")
        st.latex(r"P(X = x) = (1-p)^{x}\,p")
        st.latex(rf"P(X = {t5 - 1}) = {q5:.3f}^{{{t5 - 1}}} \times {p5:.3f} = \mathbf{{{prob5:.4f}}}")
        st.latex(rf"\mu = \frac{{1-p}}{{p}} = \frac{{{q5:.3f}}}{{{p5:.3f}}} = \mathbf{{{mean2:.2f}}}")
        st.latex(rf"\sigma = \sqrt{{\frac{{1-p}}{{p^2}}}} = \mathbf{{{sd5:.2f}}}")

        x_ii = list(range(0, kmax5))
        fig_c2 = go.Figure(go.Bar(x=x_ii, y=[(q5 ** k) * p5 for k in x_ii],
                                  marker_color=[RED if k == t5 - 1 else ORANGE for k in x_ii],
                                  hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        fig_c2.add_vline(x=mean2, line_dash="dash", line_color="black", annotation_text=f"μ = {mean2:.2f}")
        fig_c2.update_layout(title="Case II: the same bars, moved one step left to start at x = 0", height=300,
                             xaxis=dict(title="x = number of failures (success not counted)", range=[-0.7, kmax5 + 0.7]),
                             yaxis_title="P(X = x)", margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_c2, width='stretch', key="fig_c2")
        st.markdown(f"**Meaning of $\\mu$:** on average there are {mean2:.2f} failures before the first {succ}.")

    st.markdown("---")
    st.markdown("### What changed, and what did not")
    st.dataframe(pd.DataFrame({
        "": ["What X counts", "Smallest value of x", "This run is recorded as", "Probability of this run", "Mean", "Standard deviation"],
        "Case I": ["trials up to and including the success", "1", f"x = {t5}", f"{prob5:.4f}", f"1/p = {mean1:.2f}", f"{sd5:.2f}"],
        "Case II": ["failures before the success", "0", f"x = {t5 - 1}", f"{prob5:.4f}", f"(1-p)/p = {mean2:.2f}", f"{sd5:.2f}"],
    }), width='stretch', hide_index=True)
    st.success(f"The **red bar has the same height** in both charts: it is the same event, only labelled differently. "
               f"The two means differ by exactly 1 ({mean1:.2f} − {mean2:.2f} = 1), the one successful trial that Case II does not count. "
               "The **standard deviation is identical**, because sliding every bar one step to the left does not make the distribution any wider. "
               "Always read the question first: does it count the successful trial or not?")
    st.caption("Notice also that the mean does not have to be a whole number, even though $x$ itself must be.")
# ==========================================
# TAB 6: KEY TERMS (ENGLISH / 繁體中文)
# ==========================================
with tab6:
    st.header("6. Key Terms 中英對照")
    KEY_TERMS = [
        ("geometric distribution", "幾何分配 / 幾何分布"),
        ("geometric experiment", "幾何實驗"),
        ("Bernoulli trial", "白努利試驗(伯努利試驗)"),
        ("success / failure", "成功 / 失敗"),
        ("first success", "第一次成功"),
        ("number of trials until the first success", "第一次成功所需的試驗次數"),
        ("number of failures before the first success", "第一次成功前的失敗次數"),
        ("constant probability", "固定機率(機率不變)"),
        ("independent", "獨立"),
        ("memoryless (property)", "無記憶性"),
        ("conditional probability", "條件機率"),
        ("geometric progression (sequence)", "等比數列(幾何數列)"),
        ("common ratio", "公比"),
        ("parameter", "參數(母數)"),
        ("mean / expected value", "平均數 / 期望值"),
        ("standard deviation", "標準差"),
    ]
    st.dataframe(pd.DataFrame(KEY_TERMS, columns=["English", "繁體中文"]),
                 width='stretch', hide_index=True, height=38 * (len(KEY_TERMS) + 1) + 3)