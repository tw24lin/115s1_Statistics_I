import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="4.4 Poisson Distribution", page_icon="⏱️", layout="wide")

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
QUESTIONS = ["exactly x  (=)", "at most x  (≤)", "at least x  (≥)", "less than x  (<)", "more than x  (>)"]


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


def pois_pmf(x, mu):
    """P(X = x) = mu^x e^(-mu) / x!   (computed with logarithms so mu = 147 does not overflow)"""
    if x < 0:
        return 0.0
    if mu <= 0:
        return 1.0 if x == 0 else 0.0
    return math.exp(x * math.log(mu) - mu - math.lgamma(x + 1))


def pois_cdf(x, mu):
    """P(X <= x)"""
    return sum(pois_pmf(k, mu) for k in range(0, int(x) + 1)) if x >= 0 else 0.0


def binom_pmf(x, n, p):
    """b(x) = C(n, x) p^x q^(n-x)   (computed with logarithms so n = 2000 does not overflow)"""
    if x < 0 or x > n:
        return 0.0
    if p <= 0:
        return 1.0 if x == 0 else 0.0
    if p >= 1:
        return 1.0 if x == n else 0.0
    return math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1)
                    + x * math.log(p) + (n - x) * math.log(1 - p))


def binom_cdf(x, n, p):
    return sum(binom_pmf(k, n, p) for k in range(0, int(min(x, n)) + 1)) if x >= 0 else 0.0


def event_prob(question, x, pmf, cdf):
    """
    Exact probability for an English probability question.
    Open-ended tails ("more than", "at least") use the complement, because a Poisson count has no upper limit.
    """
    if question.startswith("exactly"):
        return pmf(x), "="
    if question.startswith("at most"):
        return cdf(x), r"\le"
    if question.startswith("less than"):
        return cdf(x - 1), "<"
    if question.startswith("at least"):
        return 1 - cdf(x - 1), r"\ge"
    return 1 - cdf(x), ">"


def in_event(question, k, x):
    """Is the value k inside the event? (used to colour the bars red)"""
    if question.startswith("exactly"):
        return k == x
    if question.startswith("at most"):
        return k <= x
    if question.startswith("less than"):
        return k < x
    if question.startswith("at least"):
        return k >= x
    return k > x


def x_max(mu):
    """How far to the right to draw the bars: well past the mean, so almost all probability is visible."""
    return int(max(10, math.ceil(mu + 5 * math.sqrt(mu) + 3)))


def tex_num(log10_value):
    """Write a (possibly astronomically large or small) positive number in LaTeX, given its log10."""
    if -3 < log10_value < 7:
        return f"{10 ** log10_value:,.4f}"
    e = math.floor(log10_value)
    return rf"{10 ** (log10_value - e):.3f} \times 10^{{{e}}}"


# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
@st.cache_data
def generate_alert_data(n_days=30, rate=6.0, seed=42):
    """
    Simulates 30 days of bad-check alerts at a bank. Alerts arrive at random moments of a 24-hour day
    (continuous time) at an average rate of 6 per day. Counting them per day gives a Poisson count.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(1, n_days + 1):
        k = rng.poisson(rate)
        for t in np.sort(rng.uniform(0, 24, k)):
            rows.append({
                "Day": day,
                "Time": f"{int(t):02d}:{int((t % 1) * 60):02d}",
                "Hour_of_Day": round(float(t), 3),
                "Check_Amount_USD": round(float(rng.lognormal(6.0, 0.6)), 2),
            })
    alerts = pd.DataFrame(rows)
    alerts.insert(0, "Alert_ID", range(1, len(alerts) + 1))
    daily = alerts.groupby("Day").size().reindex(range(1, n_days + 1), fill_value=0)
    return alerts, daily


alerts_df, daily_counts = generate_alert_data()

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("⏱️ Intuition Engine: The Poisson Distribution")

st.success("""
**🎯 Core Objective:** Some events have no "number of trials": bad checks, customer arrivals, trade orders, flaws in glass.
They simply *happen* at random moments, at some average rate. The Poisson distribution counts how many happen in a window.
You will watch continuous time turn into a discrete count, break the assumptions on purpose to see what goes wrong,
and discover why the Poisson is what the binomial becomes when trials get tiny and numerous.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (30 simulated days of bad-check alerts at a bank)", expanded=False):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(alerts_df.head(6), width='stretch', hide_index=True)
        st.caption("Each row is one alert. Its time is a **continuous** measurement (any moment of the day).")
    with col2:
        st.markdown(f"""
        **Alerts recorded:** {len(alerts_df):,} over {len(daily_counts)} days

        **Random variable:** $X$ = the number of bad-check alerts in **one day**

        **Average per day:** {daily_counts.mean():.2f} (the bank's long-run rate is 6)

        **Variance of daily counts:** {daily_counts.var(ddof=0):.2f}

        Notice the variance is close to the mean. Remember that: it is the Poisson fingerprint (Tab 4).
        """)

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "1. Poisson Experiment",
    "2. Assumptions",
    "3. PMF & Notation",
    "4. Mean, Variance & Std Dev",
    "5. Continuous → Discrete Counts",
    "6. Binomial vs Poisson",
    "7. Poisson Approximation of Binomial",
    "8. Key Terms 中英對照",
])

# ==========================================
# TAB 1: CHARACTERISTICS OF A POISSON EXPERIMENT
# ==========================================
with tab1:
    st.header("1. The Poisson Experiment and Its Characteristics")
    st.info("💡 **Intuition:** Stand at the bank's back office for one day and press a counter every time a bad check arrives. "
            "You did not decide in advance how many checks to examine, and there is nothing to count as a 'failure'. "
            "You only count **how many times the event happened in the window**. That count is a Poisson random variable.")

    col_a, col_b = st.columns([1, 1.7])
    with col_a:
        mu1 = st.slider("Average bad-check alerts per day (μ):", 0.5, 20.0, 6.0, 0.5, key="pe_mu")
        if st.button("🎲 Simulate 10 new days", key="pe_btn"):
            st.session_state["pe_seed"] = st.session_state.get("pe_seed", 0) + 1

        st.markdown("### The characteristics")
        st.markdown("""
        1. **Count events in a fixed interval** of time or space (here: one day), when the events happen at a **known average rate** μ.
        2. **Events happen independently of the time since the last event.** An alert at 10:02 does not make the next one arrive sooner or later.
        3. **$X$ = the number of occurrences in the interval of interest.** $x = 0, 1, 2, 3, \\dots$ with **no upper limit**.
        """)
        st.markdown("### Why this is not a binomial")
        st.markdown("Try asking: *\"How many times did a bad check **not** arrive today?\"* The question has no answer. "
                    "There is no list of trials, so there is no $n$ and no count of failures. Only the count of occurrences makes sense.")

    with col_b:
        rng = np.random.default_rng(61 + st.session_state.get("pe_seed", 0))
        n_show = 10
        day_k = rng.poisson(mu1, size=n_show)
        fig_tl = go.Figure()
        for i, k in enumerate(day_k, start=1):
            fig_tl.add_shape(type="line", x0=0, x1=24, y0=i, y1=i, line=dict(color=GREY, width=1))
            times = np.sort(rng.uniform(0, 24, k))
            fig_tl.add_trace(go.Scatter(
                x=times, y=[i] * k, mode="markers",
                marker=dict(color=RED, size=11, line=dict(color="white", width=1)),
                hovertemplate="Day " + str(i) + "<br>%{x:.2f} h<extra></extra>",
            ))
            fig_tl.add_annotation(x=24.4, y=i, text=f"<b>x = {k}</b>", showarrow=False, xanchor="left", font=dict(size=13))
        fig_tl.update_layout(
            title="10 simulated days. Each red dot is one alert, at a random moment of the day.",
            title_font_size=13, height=470, showlegend=False,
            xaxis=dict(title="Time of day in hours (continuous)", range=[0, 27.5], dtick=2),
            yaxis=dict(title="Day", autorange="reversed", dtick=1),
            margin=dict(t=40, b=0, l=0, r=0),
        )
        st.plotly_chart(fig_tl, width='stretch', key="fig_tl")
        st.caption(f"Each row produces one value of $x$. These 10 days averaged {day_k.mean():.1f} alerts; the rate is μ = {mu1:.1f}. "
                   "Look at the gaps: the dots bunch up in some places and leave long gaps in others, purely by chance. "
                   "Raise μ and the counts grow; lower it to 0.5 and many days end with $x = 0$.")

# ==========================================
# TAB 2: ASSUMPTIONS (a world where each assumption holds vs a world where it is broken)
# ==========================================
with tab2:
    st.header("2. The Three Assumptions Behind the Poisson")
    st.info("💡 **Intuition:** The Poisson formula uses only one number, the average μ. That only works if events arrive "
            "**steadily**, **one at a time**, and **without remembering the last hour**. Pick an assumption, compare a world "
            "where it holds (left) with a world where it is broken (right), and see how far the Poisson prediction is off.")

    pick2 = st.radio("Choose an assumption:", [
        "1. The average rate stays the same",
        "2. No two events at the same moment",
        "3. One interval does not affect the next",
    ], horizontal=True, key="as_pick")
    if st.button("🎲 Simulate another day", key="as_btn"):
        st.session_state["as_seed"] = st.session_state.get("as_seed", 0) + 1
    rng = np.random.default_rng(71 + st.session_state.get("as_seed", 0))  # the day shown in the charts
    long_run = np.random.default_rng(7)                                    # many days, for the percentages
    MU = 4  # every world averages 4 alerts per hour

    # ---------- Assumption 1: constant rate ----------
    if pick2.startswith("1"):
        st.markdown("**Story:** a bank gets about 32 bad-check alerts in an 8-hour day, so **4 per hour on average**. "
                    "The Poisson uses μ = 4 for **every** hour. But what if most checks arrive at lunchtime?")
        hours = [f"{9 + h}:00" for h in range(8)]
        rates_lunch = np.array([1, 1, 2, 10, 10, 2, 3, 3])  # still 32 per day, but crowded at 12:00-14:00
        c1, c2 = st.columns(2)
        for col, counts, title, colour, k in [
            (c1, rng.poisson(MU, 8), "✅ Holds: every hour averages 4", BLUE, "fig_as1_ok"),
            (c2, rng.poisson(rates_lunch), "❌ Broken: a lunchtime rush", ORANGE, "fig_as1_bad"),
        ]:
            with col:
                fig = go.Figure(go.Bar(x=hours, y=counts, marker_color=colour, text=counts, textposition="outside"))
                fig.add_hline(y=MU, line_dash="dash", line_color="black", annotation_text="Poisson assumes 4 every hour")
                fig.update_layout(title=title, height=300, xaxis_title="Hour starting", yaxis=dict(title="Alerts in the hour", range=[0, 20]),
                                  margin=dict(t=40, b=0, l=0, r=0))
                st.plotly_chart(fig, width='stretch', key=k)
        ok, bad = long_run.poisson(MU, (500, 8)), long_run.poisson(rates_lunch, (500, 8))
        table = pd.DataFrame({
            "Over many days…": ["Share of hours with 0 alerts (very quiet)", "Share of hours with 8 or more alerts (very busy)"],
            "Poisson predicts": [f"{pois_pmf(0, MU):.1%}", f"{1 - pois_cdf(7, MU):.1%}"],
            "✅ World where it holds": [f"{(ok == 0).mean():.1%}", f"{(ok >= 8).mean():.1%}"],
            "❌ World where it is broken": [f"{(bad == 0).mean():.1%}", f"{(bad >= 8).mean():.1%}"],
        })
        lesson = ("In the lunchtime world, very quiet hours **and** very busy hours are both far more common than the Poisson predicts. "
                  "One average for the whole day hides two different kinds of hour. "
                  "**Fix:** use a separate μ for lunchtime and for the rest of the day.")

    # ---------- Assumption 2: no simultaneous events ----------
    elif pick2.startswith("2"):
        st.markdown("**Story:** bad checks normally arrive one at a time. But suppose a fraud ring deposits a **bundle of 3 checks "
                    "at exactly the same moment**. The average is still 4 checks per hour.")
        c1, c2 = st.columns(2)
        t_ok = rng.uniform(0, 180, rng.poisson(MU * 3))
        t_bundle = rng.uniform(0, 180, rng.poisson(MU))
        for col, xs_t, ys_t, title, colour, k in [
            (c1, t_ok, [1] * len(t_ok), "✅ Holds: one check at a time", BLUE, "fig_as2_ok"),
            (c2, np.repeat(t_bundle, 3), [1, 2, 3] * len(t_bundle), "❌ Broken: bundles of 3 at the same moment", ORANGE, "fig_as2_bad"),
        ]:
            with col:
                fig = go.Figure(go.Scatter(x=xs_t, y=ys_t, mode="markers", marker=dict(color=colour, size=12, line=dict(color="white", width=1)),
                                           hoverinfo="skip"))
                fig.update_layout(title=title, height=200, showlegend=False, xaxis=dict(title="Minutes (3 hours shown)", range=[0, 180]),
                                  yaxis=dict(visible=False, range=[0, 4]), margin=dict(t=40, b=0, l=0, r=0))
                st.plotly_chart(fig, width='stretch', key=k)
        ok, bad = long_run.poisson(MU, 3000), 3 * long_run.poisson(MU / 3, 3000)
        xs2 = list(range(0, 15))
        c3, c4 = st.columns(2)
        for col, data, colour, k in [(c3, ok, BLUE, "fig_as2_okh"), (c4, bad, ORANGE, "fig_as2_badh")]:
            with col:
                fig = go.Figure()
                fig.add_trace(go.Bar(x=xs2, y=[(data == v).mean() for v in xs2], marker_color=colour, name="What happened"))
                fig.add_trace(go.Scatter(x=xs2, y=[pois_pmf(v, MU) for v in xs2], mode="markers", name="Poisson prediction",
                                         marker=dict(color="black", size=9, symbol="diamond")))
                fig.update_layout(title="Checks per hour, over many hours", height=280, xaxis=dict(title="x = checks in one hour", dtick=1),
                                  yaxis=dict(title="Share of hours", range=[0, 0.45]), legend=dict(orientation="h", y=1.2),
                                  margin=dict(t=60, b=0, l=0, r=0))
                st.plotly_chart(fig, width='stretch', key=k)
        table = pd.DataFrame({
            "Over many hours…": ["Share of hours with exactly 4 checks", "Share of hours with 0 checks"],
            "Poisson predicts": [f"{pois_pmf(4, MU):.1%}", f"{pois_pmf(0, MU):.1%}"],
            "✅ World where it holds": [f"{(ok == 4).mean():.1%}", f"{(ok == 0).mean():.1%}"],
            "❌ World where it is broken": [f"{(bad == 4).mean():.1%}", f"{(bad == 0).mean():.1%}"],
        })
        lesson = ("With bundles, the count can only be 0, 3, 6, 9, …: an hour with exactly 4 checks is impossible, "
                  "while the Poisson says it is the most common result. The Poisson counts things that arrive **one at a time**. "
                  "**Fix:** count the *deposits* instead of the checks. Deposits do arrive one at a time, at μ = 4/3 per hour.")

    # ---------- Assumption 3: independent intervals ----------
    else:
        st.markdown("**Story:** suppose a busy hour causes a backlog (for example, a system outage), so the **next hour tends to be busy too**. "
                    "The average is still about 4 alerts per hour. A **busy hour** here means 6 or more alerts.")
        def chain(gen, n):
            """Each hour's average depends on how many alerts the previous hour had."""
            out, prev = np.zeros(n, dtype=int), MU
            for t in range(n):
                out[t] = gen.poisson(1 + 0.75 * prev)
                prev = out[t]
            return out
        hrs = list(range(1, 41))
        c1, c2 = st.columns(2)
        for col, counts, title, k in [
            (c1, rng.poisson(MU, 40), "✅ Holds: busy hours are scattered", "fig_as3_ok"),
            (c2, chain(rng, 40), "❌ Broken: busy hours come in streaks", "fig_as3_bad"),
        ]:
            with col:
                fig = go.Figure(go.Bar(x=hrs, y=counts, marker_color=[RED if c >= 6 else GREY for c in counts]))
                fig.add_hline(y=6, line_dash="dot", line_color="black", annotation_text="busy = 6 or more")
                fig.update_layout(title=title, height=300, xaxis_title="Hour number (40 hours in a row)",
                                  yaxis=dict(title="Alerts in the hour", range=[0, 18]), margin=dict(t=40, b=0, l=0, r=0))
                st.plotly_chart(fig, width='stretch', key=k)
        ok, bad = long_run.poisson(MU, 20000), chain(long_run, 20000)

        def after_busy(x):
            prev_busy = x[:-1] >= 6
            return (x[1:][prev_busy] >= 6).mean()

        table = pd.DataFrame({
            "Over many hours…": ["Chance that any hour is busy", "Chance that the hour right AFTER a busy hour is busy"],
            "Poisson predicts": [f"{1 - pois_cdf(5, MU):.1%}", f"{1 - pois_cdf(5, MU):.1%}"],
            "✅ World where it holds": [f"{(ok >= 6).mean():.1%}", f"{after_busy(ok):.1%}"],
            "❌ World where it is broken": [f"{(bad >= 6).mean():.1%}", f"{after_busy(bad):.1%}"],
        })
        lesson = ("When hours are independent, knowing that the last hour was busy changes nothing: the two numbers in each column match. "
                  "This is the same test of independence as in Week 7: P(busy | last hour busy) = P(busy). "
                  "In the streaky world they do not match, and the Poisson badly underestimates the chance of another busy hour.")

    st.markdown("### How far off is the Poisson?")
    st.dataframe(table, width='stretch', hide_index=True)
    st.success(f"**What goes wrong:** {lesson}")

    # ---------- Quick check ----------
    st.markdown("---")
    st.markdown("### Quick check: which assumption is broken?")
    OPTS = ["1. The average rate stays the same", "2. No two events at the same moment",
            "3. One interval does not affect the next", "None: the Poisson fits"]
    CHECKS = [
        ("A café counts customers per hour from 7 a.m. to 7 p.m., but there is a big rush at 8 a.m. and another at noon.", 0),
        ("An insurer counts claims per day, but one hailstorm produces 40 claims within the same few minutes.", 1),
        ("After a news story about a data breach, a bank's fraud hotline stays busy for several hours in a row.", 2),
        ("A help desk counts emails per hour on a steady weekday afternoon; customers write independently of each other.", 3),
    ]
    reveal_checks = st.toggle("Show the answers", key="as_reveal")
    for i, (text, ans) in enumerate(CHECKS):
        choice = st.radio(f"**{chr(97 + i)}.** {text}", OPTS, index=None, horizontal=True, key=f"as_check_{i}")
        if reveal_checks:
            if choice == OPTS[ans]:
                st.markdown(f"✅ Correct: **{OPTS[ans]}**")
            else:
                st.markdown(f"➡️ Answer: **{OPTS[ans]}**")
# ==========================================
# TAB 3: PMF AND NOTATION
# ==========================================
with tab3:
    st.header("3. The Poisson Probability Mass Function and Notation")
    st.info("💡 **Intuition:** The formula needs only **one number**, the average μ for your interval. "
            "Read it in pieces: $e^{-\\mu}$ is the chance of **no events at all**; $\\mu^x$ grows the chance of seeing more events "
            "when the average is high; $x!$ divides out the different orders in which the same $x$ events could have arrived.")
    st.latex(r"X \sim P(\mu) \qquad P(X = x) = \frac{\mu^{x}\, e^{-\mu}}{x!} \qquad x = 0, 1, 2, 3, \dots")
    st.caption("Read $X \\sim P(\\mu)$ as \"X is a random variable with a Poisson distribution\". μ (some books write λ) is the mean "
               "number of occurrences in the interval of interest. $e \\approx 2.71828$ is the base of the natural logarithm. "
               "Naming note: the textbook calls the formula a *probability distribution function*; for a discrete random variable "
               "the precise name is probability **mass** function (PMF).")

    PRE3 = {
        "Bank: fewer than 5 bad checks in a day (μ = 6)": (6.0, 5, 3),
        "Fraud desk: exactly 3 alerts in an hour (μ = 4.5)": (4.5, 3, 0),
        "Newsroom: reporter says \"uh\" more than 2 times (μ = 2)": (2.0, 2, 4),
        "Electronics store: fewer than 8 returns in a day (μ = 10)": (10.0, 8, 3),
        "Email: at most 160 emails in a day (μ = 147)": (147.0, 160, 1),
    }
    col_p1, col_p2 = st.columns([1, 1.6])
    with col_p1:
        pre3 = st.selectbox("Choose a scenario:", list(PRE3), key="pm_pre")
        d_mu, d_x, d_q = PRE3[pre3]
        tag3 = pre3[:6]
        mu3 = st.slider("Average number of events in the interval (μ):", 0.5, 200.0, d_mu, 0.5, key=f"pm_mu_{tag3}")
        x3 = sticky_slider("Value of $x$ in the question:", 0, x_max(mu3), d_x, f"pm_x_{tag3}", dep=mu3)
        q3 = st.radio("Probability question:", QUESTIONS, index=d_q, key=f"pm_q_{tag3}")

        # --- the three pieces of the formula, for P(X = x) ---
        log_top = x3 * math.log10(mu3)
        log_exp = -mu3 / math.log(10)
        log_fact = math.lgamma(x3 + 1) / math.log(10)
        st.markdown(f"### Build $P(X = {x3})$ piece by piece")
        st.latex(rf"\mu^{{x}} = {mu3:g}^{{{x3}}} = {tex_num(log_top)}")
        st.latex(rf"e^{{-\mu}} = e^{{-{mu3:g}}} = {tex_num(log_exp)} \quad \leftarrow P(X = 0)")
        st.latex(rf"x! = {x3}! = {tex_num(log_fact)}")
        st.latex(rf"P(X = {x3}) = \frac{{{tex_num(log_top)} \times {tex_num(log_exp)}}}{{{tex_num(log_fact)}}} = \mathbf{{{pois_pmf(x3, mu3):.4f}}}")

        ans3, sym3 = event_prob(q3, x3, lambda k: pois_pmf(k, mu3), lambda k: pois_cdf(k, mu3))
        st.markdown("### Answer your question")
        st.latex(rf"P(X {sym3} {x3}) = \mathbf{{{ans3:.4f}}}")
        if q3.startswith("more than"):
            st.markdown(f"The red bars go on **forever** to the right, so we cannot add them all. Use the complement: "
                        f"$P(X > {x3}) = 1 - P(X \\le {x3}) = 1 - {pois_cdf(x3, mu3):.4f}$.")
        elif q3.startswith("at least"):
            st.markdown(f"The red bars go on **forever** to the right. Use the complement: "
                        f"$P(X \\ge {x3}) = 1 - P(X \\le {x3 - 1}) = 1 - {pois_cdf(x3 - 1, mu3):.4f}$.")
        else:
            st.markdown("Add the red bars. The values of $x$ cannot happen together, so the addition rule applies.")

    with col_p2:
        xs3 = list(range(0, x_max(mu3) + 1))
        if mu3 > 40:  # zoom in on the part of the axis where the probability actually is
            xs3 = list(range(max(0, int(mu3 - 5 * math.sqrt(mu3))), x_max(mu3) + 1))
        fig_pm = go.Figure(go.Bar(x=xs3, y=[pois_pmf(k, mu3) for k in xs3],
                                  marker_color=[RED if in_event(q3, k, x3) else GREY for k in xs3],
                                  hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        fig_pm.add_vline(x=mu3, line_dash="dash", line_color="black", annotation_text=f"μ = {mu3:g}")
        fig_pm.update_layout(title=f"X ~ P({mu3:g}): red bars answer your question", height=380,
                             xaxis_title="x = number of events in the interval", yaxis_title="P(X = x)",
                             margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_pm, width='stretch', key="fig_pm")
        st.caption("The chart stops where the bars become too small to see, but the distribution itself never ends: "
                   "any count is possible, just less and less likely.")

        st.markdown("### Why the peak sits near μ")
        st.markdown("Each bar is the bar before it multiplied by $\\dfrac{\\mu}{x}$:")
        st.latex(r"\frac{P(X = x)}{P(X = x - 1)} = \frac{\mu}{x}")
        st.markdown(f"While $x$ is smaller than μ = {mu3:g}, that ratio is bigger than 1 and the bars **climb**. "
                    f"Once $x$ passes μ, the ratio drops below 1 and the bars **fall**. So the tallest bar is at (or right next to) μ.")

# ==========================================
# TAB 4: MEAN, VARIANCE, STANDARD DEVIATION
# ==========================================
with tab4:
    st.header("4. Mean, Variance and Standard Deviation")
    st.info("💡 **Intuition:** The Poisson has a remarkable property: **the variance is the same number as the mean**. "
            "One number, μ, sets both the centre and the spread. A branch that averages 25 alerts a day will swing around much more "
            "(in alerts) than one that averages 4, but much *less* as a percentage of its average.")
    c_a, c_b, c_c = st.columns(3)
    c_a.latex(r"\text{Mean} = \mu")
    c_b.latex(r"\sigma^2 = \mu")
    c_c.latex(r"\sigma = \sqrt{\mu}")

    col_m1, col_m2 = st.columns([1, 1.7])
    with col_m1:
        mu4 = st.slider("Average events per interval (μ):", 0.5, 60.0, 4.5, 0.5, key="mv_mu")
        sd4 = math.sqrt(mu4)
        st.latex(rf"\sigma^2 = {mu4:g} \qquad \sigma = \sqrt{{{mu4:g}}} = \mathbf{{{sd4:.3f}}}")
        st.markdown(f"**In words:** intervals average **{mu4:g}** events, and a typical interval lands about **{sd4:.2f}** events away from that.")
        st.metric("Spread relative to the mean, σ / μ", f"{sd4 / mu4:.1%}")

        st.markdown("### Check with simulated intervals")
        n_sim4 = st.select_slider("Number of intervals simulated:", [10, 50, 200, 1000, 10000, 100000], value=50, key="mv_n")
        if st.button("🎲 Simulate again", key="mv_btn"):
            st.session_state["mv_seed"] = st.session_state.get("mv_seed", 0) + 1
        sim4 = np.random.default_rng(81 + st.session_state.get("mv_seed", 0)).poisson(mu4, n_sim4)
        s1, s2 = st.columns(2)
        s1.metric("Simulated mean", f"{sim4.mean():.2f}", f"{sim4.mean() - mu4:+.2f} vs μ", delta_color="off")
        s2.metric("Simulated variance", f"{sim4.var():.2f}", f"{sim4.var() - mu4:+.2f} vs μ", delta_color="off")
        st.caption("With few intervals the two numbers wander. With 100,000 they both settle on μ: mean = variance.")

        if mu4 < 5:
            st.warning(f"**Shape: clearly skewed right.** With μ = {mu4:g} the count cannot go below 0, so the bars pile up near 0 "
                       "and leave a long tail to the right.")
        else:
            st.success(f"**Shape: becoming symmetric.** With μ = {mu4:g} the bars are far from the wall at 0, "
                       "so the tail on the left has room to form and the hill looks more and more like a bell.")

    with col_m2:
        xs4 = list(range(0, x_max(mu4) + 1))
        fig_mv = go.Figure()
        fig_mv.add_vrect(x0=mu4 - sd4, x1=mu4 + sd4, fillcolor=ORANGE, opacity=0.18, line_width=0,
                         annotation_text="μ ± σ", annotation_position="top left")
        fig_mv.add_trace(go.Bar(x=xs4, y=[pois_pmf(k, mu4) for k in xs4], name="Poisson formula", marker_color=BLUE))
        fig_mv.add_trace(go.Scatter(x=xs4, y=[(sim4 == k).mean() for k in xs4], name=f"Share of {n_sim4:,} simulated intervals",
                                    mode="markers", marker=dict(color="black", size=8, symbol="diamond")))
        fig_mv.add_vline(x=mu4, line_dash="dash", line_color="black", annotation_text=f"μ = {mu4:g}")
        fig_mv.update_layout(title="Centre (dashed line) and typical spread (shaded band)", height=360,
                             xaxis_title="x = events in the interval", yaxis_title="P(X = x)",
                             legend=dict(orientation="h", y=1.14), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_mv, width='stretch', key="fig_mv")

        mus = np.linspace(0.5, 60, 120)
        fig_rel = go.Figure()
        fig_rel.add_trace(go.Scatter(x=mus, y=np.sqrt(mus), name="σ = √μ (spread in events)", line=dict(color=BLUE, width=3)))
        fig_rel.add_trace(go.Scatter(x=mus, y=1 / np.sqrt(mus), name="σ / μ (spread as a share of the mean)",
                                     line=dict(color=RED, width=3, dash="dot"), yaxis="y2"))
        fig_rel.add_vline(x=mu4, line_dash="dash", line_color="black")
        fig_rel.update_layout(title="Bigger averages: more spread in events, less spread in percent", height=270,
                              xaxis_title="μ", yaxis=dict(title="σ"), yaxis2=dict(title="σ / μ", overlaying="y", side="right"),
                              legend=dict(orientation="h", y=1.25), margin=dict(t=70, b=0, l=0, r=0))
        st.plotly_chart(fig_rel, width='stretch', key="fig_rel")

# ==========================================
# TAB 5: CONTINUOUS -> DISCRETE (CHANGING THE INTERVAL)
# ==========================================
with tab5:
    st.header("5. Turning a Continuous Measure into a Discrete Count")
    st.info("💡 **Intuition:** Time (and distance, area, volume) is continuous. The Poisson turns it into something we can count "
            "by cutting it into intervals and counting occurrences in each one. **You choose the interval**, and μ scales with it: "
            "half the interval, half the average. Any continuous measure that can be cut up this way can use the Poisson.")
    st.latex(r"\mu_{\text{your interval}} = \text{rate per unit} \times \text{length of your interval}")

    medium = st.radio("What is being cut into intervals?", [
        "⏱️ Time: customers arriving at a store during a 12-hour day",
        "🧩 Space: flaw \"dots\" in a sheet of windshield glass",
    ], horizontal=True, key="cd_medium")

    if medium.startswith("⏱️"):
        PRE5 = {
            "Free exploration": (120, 60, 10, 0),
            "Store: exactly 35 customers in the first 4 hours": (120, 240, 35, 0),
            "Store: more than 12 customers in the first hour": (120, 60, 12, 4),
            "Store: fewer than 12 customers in the first 2 hours": (120, 120, 12, 3),
            "Phone: more than 1 call in 15 minutes (6 calls per 2 hours)": (36, 15, 1, 4),
        }
        col_t1, col_t2 = st.columns([1, 1.7])
        with col_t1:
            pre5 = st.selectbox("Choose a scenario:", list(PRE5), key="cd_pre")
            r_day, d_len, d_x, d_q = PRE5[pre5]
            tag5 = pre5[:6]
            rate5 = st.slider("Average arrivals per 12-hour day:", 6, 300, r_day, 6, key=f"cd_rate_{tag5}")
            length5 = st.select_slider("Length of your interval (minutes):", [5, 10, 15, 20, 30, 60, 120, 240, 360],
                                       value=d_len, key=f"cd_len_{tag5}")
            mu5 = rate5 * length5 / 720
            st.latex(rf"\mu = {rate5} \times \frac{{{length5}}}{{720}} = \mathbf{{{mu5:.3f}}} \text{{ arrivals per {length5}-minute interval}}")

            x5 = sticky_slider("Value of $x$:", 0, x_max(mu5), d_x, f"cd_x_{tag5}", dep=f"{rate5}_{length5}")
            q5 = st.radio("Probability question:", QUESTIONS, index=d_q, key=f"cd_q_{tag5}")
            ans5, sym5 = event_prob(q5, x5, lambda k: pois_pmf(k, mu5), lambda k: pois_cdf(k, mu5))
            st.latex(rf"X \sim P({mu5:.3f}) \qquad P(X {sym5} {x5}) = \mathbf{{{ans5:.4f}}}")

        with col_t2:
            if st.button("🎲 Simulate another day", key="cd_btn"):
                st.session_state["cd_seed"] = st.session_state.get("cd_seed", 0) + 1
            rng = np.random.default_rng(91 + st.session_state.get("cd_seed", 0))
            k_day = rng.poisson(rate5)
            t_day = np.sort(rng.uniform(0, 720, k_day))
            edges = np.arange(0, 721, length5)
            per_block = np.histogram(t_day, bins=edges)[0]

            fig_day = go.Figure(go.Scatter(x=t_day, y=rng.uniform(0.15, 0.85, k_day), mode="markers",
                                           marker=dict(color=RED, size=7), hovertemplate="minute %{x:.1f}<extra></extra>"))
            if len(per_block) <= 48:
                for e in edges[1:-1]:
                    fig_day.add_vline(x=e, line_color="black", line_width=1)
            if len(per_block) <= 24:
                for b, c in enumerate(per_block):
                    fig_day.add_annotation(x=edges[b] + length5 / 2, y=1.08, text=f"<b>{c}</b>", showarrow=False, font=dict(size=12))
            fig_day.update_layout(title=f"One simulated day ({k_day} arrivals). Numbers above = count in each {length5}-minute interval.",
                                  title_font_size=13, height=230, showlegend=False,
                                  xaxis=dict(title="Minutes since opening (continuous time)", range=[0, 720]),
                                  yaxis=dict(visible=False, range=[0, 1.2]), margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_day, width='stretch', key="fig_day")

            counts = []
            for _ in range(300):
                kk = rng.poisson(rate5)
                counts.append(np.histogram(rng.uniform(0, 720, kk), bins=edges)[0])
            counts = np.concatenate(counts)
            xs5 = list(range(0, x_max(mu5) + 1))
            fig_cd = go.Figure()
            fig_cd.add_trace(go.Bar(x=xs5, y=[pois_pmf(k, mu5) for k in xs5], name=f"Poisson formula, μ = {mu5:.3f}",
                                    marker_color=[RED if in_event(q5, k, x5) else BLUE for k in xs5]))
            fig_cd.add_trace(go.Scatter(x=xs5, y=[(counts == k).mean() for k in xs5], name=f"Counts from {len(counts):,} simulated intervals",
                                        mode="markers", marker=dict(color="black", size=8, symbol="diamond")))
            fig_cd.update_layout(title="Count the arrivals in each interval: the counts follow the Poisson", height=330,
                                 xaxis_title=f"x = arrivals in one {length5}-minute interval", yaxis_title="Probability",
                                 legend=dict(orientation="h", y=1.15), margin=dict(t=60, b=0, l=0, r=0))
            st.plotly_chart(fig_cd, width='stretch', key="fig_cd")
            st.caption("Shrink the interval to 5 minutes: most intervals hold 0 or 1 arrivals and the bars hug the left wall. "
                       "Stretch it to 6 hours: μ grows and the hill moves right and spreads out. Same arrivals, different interval, different μ.")
    else:
        col_g1, col_g2 = st.columns([1, 1.7])
        with col_g1:
            density = st.slider("Average flaw dots per square metre of glass:", 0.1, 3.0, 0.8, 0.1, key="cd_dens")
            side = st.select_slider("Inspect square tiles with side (metres):", [0.5, 1.0, 2.0], value=1.0, key="cd_side")
            mu_g = density * side ** 2
            st.latex(rf"\mu = {density:.1f} \times ({side:g} \times {side:g}) = \mathbf{{{mu_g:.2f}}} \text{{ dots per tile}}")
            pass_g = pois_cdf(2, mu_g)
            st.metric("A tile passes inspection if it has fewer than 3 dots: P(X < 3)", f"{pass_g:.4f}")
            st.markdown("The glass area is continuous; the number of dots in a tile is a whole number. "
                        "The same idea counts **potholes per 10 miles of road** or **chocolate pieces per cookie**.")
        with col_g2:
            W, H = 10, 4
            rng = np.random.default_rng(97)
            k_g = rng.poisson(density * W * H)
            px, py = rng.uniform(0, W, k_g), rng.uniform(0, H, k_g)
            xe, ye = np.arange(0, W + 1e-9, side), np.arange(0, H + 1e-9, side)
            tile_counts = np.histogram2d(px, py, bins=[xe, ye])[0]

            fig_gl = go.Figure(go.Scatter(x=px, y=py, mode="markers", marker=dict(color=RED, size=6), hoverinfo="skip"))
            for v in xe[1:-1]:
                fig_gl.add_vline(x=v, line_color="black", line_width=1)
            for h in ye[1:-1]:
                fig_gl.add_hline(y=h, line_color="black", line_width=1)
            if tile_counts.size <= 40:
                for i in range(len(xe) - 1):
                    for j in range(len(ye) - 1):
                        fig_gl.add_annotation(x=xe[i] + side * 0.85, y=ye[j] + side * 0.85, text=f"<b>{int(tile_counts[i, j])}</b>",
                                              showarrow=False, font=dict(size=12, color=BLUE))
            fig_gl.update_layout(title="A 10 m × 4 m sheet: red dots are flaws, blue numbers count the dots in each tile",
                                 title_font_size=13, height=300, showlegend=False,
                                 xaxis=dict(range=[0, W], title="metres"), yaxis=dict(range=[0, H], title="metres", scaleanchor="x"),
                                 margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_gl, width='stretch', key="fig_gl")

            all_tiles = np.concatenate([np.histogram2d(rng.uniform(0, W, kk), rng.uniform(0, H, kk), bins=[xe, ye])[0].ravel()
                                        for kk in rng.poisson(density * W * H, 200)])
            xs_g = list(range(0, x_max(mu_g) + 1))
            fig_gh = go.Figure()
            fig_gh.add_trace(go.Bar(x=xs_g, y=[pois_pmf(k, mu_g) for k in xs_g], name=f"Poisson formula, μ = {mu_g:.2f}",
                                    marker_color=[GREEN if k < 3 else GREY for k in xs_g]))
            fig_gh.add_trace(go.Scatter(x=xs_g, y=[(all_tiles == k).mean() for k in xs_g], name="Tiles from 200 simulated sheets",
                                        mode="markers", marker=dict(color="black", size=8, symbol="diamond")))
            fig_gh.update_layout(title="Dots per tile (green = tile passes)", height=290, xaxis_title="x = dots in one tile",
                                 yaxis_title="Probability", legend=dict(orientation="h", y=1.18), margin=dict(t=60, b=0, l=0, r=0))
            st.plotly_chart(fig_gh, width='stretch', key="fig_gh")

# ==========================================
# TAB 6: BINOMIAL VS POISSON
# ==========================================
with tab6:
    st.header("6. Binomial vs Poisson")
    st.info("💡 **Intuition:** The binomial counts successes **out of a fixed number of trials**. The Poisson counts events "
            "**in a stretch of time or space**, where there is no list of trials. But you can *make* trials: cut the hour into "
            "thin slices and ask of each slice \"did an order arrive, yes or no?\". The thinner the slices, the closer the binomial gets to the Poisson.")

    st.markdown("""
    | | **Binomial** $X \\sim B(n, p)$ | **Poisson** $X \\sim P(\\mu)$ |
    |---|---|---|
    | What is fixed in advance | the number of trials $n$ | the length of the interval |
    | What $X$ counts | successes among the $n$ trials | occurrences in the interval |
    | Possible values | $0, 1, \\dots, n$ | $0, 1, 2, \\dots$ (no upper limit) |
    | Parameters | $n$ and $p$ | only $\\mu$ |
    | Mean | $np$ | $\\mu$ |
    | Variance | $npq$ (always **smaller** than the mean) | $\\mu$ (always **equal** to the mean) |
    | Can you count failures? | yes, $n - x$ | no, failures are not defined |
    | Independence | trials are independent | intervals are independent |
    """)

    st.markdown("### Slice the hour into Bernoulli trials")
    col_b1, col_b2 = st.columns([1, 1.7])
    with col_b1:
        mu6 = st.slider("Average orders per hour (μ):", 0.5, 4.0, 3.0, 0.5, key="bp_mu")
        n6 = st.select_slider("Cut the hour into n equal slices:", [4, 6, 12, 30, 60, 600, 3600], value=6, key="bp_n")
        p6 = mu6 / n6
        st.latex(rf"p = \frac{{\mu}}{{n}} = \frac{{{mu6:g}}}{{{n6}}} = {p6:.5f} \text{{ (chance an order lands in one slice)}}")
        st.latex(rf"X_{{\text{{slices}}}} \sim B({n6}, {p6:.4f}) \quad \text{{vs}} \quad X \sim P({mu6:g})")

        rng = np.random.default_rng(101)
        k_h = rng.poisson(mu6, 3000)
        undercount = 0
        demo_times = None
        for k in k_h:
            t = rng.uniform(0, 1, k)
            if len(np.unique(np.floor(t * n6))) < k:
                undercount += 1
            if demo_times is None and k >= 3:
                demo_times = np.sort(t)
        share_under = undercount / len(k_h)
        gap6 = max(abs(binom_pmf(k, n6, p6) - pois_pmf(k, mu6)) for k in range(0, 15))
        st.metric("Hours in which two orders fell into the SAME slice", f"{share_under:.1%}",
                  help="A yes/no slice can only record one order, so these hours are undercounted by the binomial view.")
        st.metric("Largest gap between the binomial and Poisson bars", f"{gap6:.4f}")
        st.markdown("With 6 slices of 10 minutes, two orders often share a slice, and the yes/no question records only one. "
                    "With 3,600 one-second slices, two orders almost never share a slice: "
                    "this is the Poisson assumption that there are **no simultaneous successes**.")

    with col_b2:
        fig_sl = go.Figure()
        if n6 <= 60:
            occupied = set(np.floor(demo_times * n6).astype(int))
            for s in occupied:
                fig_sl.add_vrect(x0=s / n6 * 60, x1=(s + 1) / n6 * 60, fillcolor=GREEN, opacity=0.25, line_width=0)
            for s in range(1, n6):
                fig_sl.add_vline(x=s / n6 * 60, line_color="black", line_width=1)
        fig_sl.add_trace(go.Scatter(x=demo_times * 60, y=[0.5] * len(demo_times), mode="markers",
                                    marker=dict(color=RED, size=14), hovertemplate="minute %{x:.2f}<extra></extra>"))
        fig_sl.update_layout(title=f"One hour with {len(demo_times)} orders. Green slices answer \"yes, an order arrived\".",
                             title_font_size=13, height=170, showlegend=False,
                             xaxis=dict(title="Minute of the hour", range=[0, 60]), yaxis=dict(visible=False, range=[0, 1]),
                             margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_sl, width='stretch', key="fig_sl")
        if n6 > 60:
            st.caption("The slices are too thin to draw, but each order still sits in its own slice.")

        xs6 = list(range(0, 13))
        fig_bp = go.Figure()
        fig_bp.add_trace(go.Bar(x=xs6, y=[binom_pmf(k, n6, p6) for k in xs6], name=f"Binomial B({n6}, {p6:.4f})", marker_color=BLUE))
        fig_bp.add_trace(go.Bar(x=xs6, y=[pois_pmf(k, mu6) for k in xs6], name=f"Poisson P({mu6:g})", marker_color=ORANGE))
        fig_bp.update_layout(barmode="group", title="More and thinner slices: the binomial becomes the Poisson", height=330,
                             xaxis=dict(title="x = orders counted in the hour", dtick=1), yaxis_title="Probability",
                             legend=dict(orientation="h", y=1.15), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_bp, width='stretch', key="fig_bp")

# ==========================================
# TAB 7: POISSON APPROXIMATION OF THE BINOMIAL
# ==========================================
with tab7:
    st.header("7. Estimating the Binomial with the Poisson")
    st.info("💡 **Intuition:** When there are **many trials** and each has a **small chance** of success, the binomial and the "
            "Poisson with the same mean $\\mu = np$ are almost identical. Why? Both have mean $np$. The binomial variance is "
            "$npq$, and when $p$ is tiny, $q$ is almost 1, so $npq \\approx np$: the spreads match too. "
            "The Poisson is easier: it needs one number, while the binomial needs a huge combination $\\binom{n}{x}$.")
    st.latex(r"B(n, p) \;\approx\; P(\mu) \quad \text{with} \quad \mu = np, \quad \text{when } n \text{ is large and } p \text{ is small}")

    PRE7 = {
        "Seismic: exactly 10 low-activity days in 200 (p = 0.0102)": (200, 0.0102, 10, 0),
        "Graduates: more than 2 of 500 seniors choose a finance master's (p = 0.01)": (500, 0.01, 2, 4),
        "Christmas lights: at most 4 defective bulbs in 100 (p = 0.03)": (100, 0.03, 4, 1),
        "Fortune cookies: more than 3 of 144 with an extra fortune (p = 0.03)": (144, 0.03, 3, 4),
        "Payments: at most 3 errors in 2,000 payments (p = 0.001)": (2000, 0.001, 3, 1),
        "Counter-example: 20 trades, p = 0.40 (approximation fails)": (20, 0.40, 8, 0),
    }
    col_a1, col_a2 = st.columns([1, 1.6])
    with col_a1:
        pre7 = st.selectbox("Choose a scenario:", list(PRE7), key="ap_pre")
        d_n, d_p, d_x, d_q = PRE7[pre7]
        tag7 = pre7[:6]
        n7 = st.slider("Number of trials ($n$):", 5, 2000, d_n, 1, key=f"ap_n_{tag7}")
        p7 = st.number_input("Probability of success on each trial ($p$):", min_value=0.0005, max_value=0.9,
                             value=float(d_p), step=0.001, format="%.4f", key=f"ap_p_{tag7}")
        mu7 = n7 * p7
        hi7 = min(n7, x_max(mu7))
        x7 = sticky_slider("Value of $x$:", 0, hi7, d_x, f"ap_x_{tag7}", dep=f"{n7}_{p7}")
        q7 = st.radio("Probability question:", QUESTIONS, index=d_q, key=f"ap_q_{tag7}")

        b_ans, sym7 = event_prob(q7, x7, lambda k: binom_pmf(k, n7, p7), lambda k: binom_cdf(k, n7, p7))
        p_ans, _ = event_prob(q7, x7, lambda k: pois_pmf(k, mu7), lambda k: pois_cdf(k, mu7))
        st.latex(rf"\mu = np = {n7} \times {p7:.4f} = {mu7:.3f}")
        m1, m2 = st.columns(2)
        sym_txt = {"=": "=", r"\le": "≤", r"\ge": "≥", "<": "<", ">": ">"}[sym7]
        m1.metric(f"Binomial (exact): P(X {sym_txt} {x7})", f"{b_ans:.4f}")
        m2.metric("Poisson (approximation)", f"{p_ans:.4f}", f"{p_ans - b_ans:+.4f}", delta_color="off")

        st.markdown("### Why the shortcut works here (or not)")
        v1, v2 = st.columns(2)
        v1.metric("Binomial variance npq", f"{mu7 * (1 - p7):.3f}")
        v2.metric("Poisson variance μ", f"{mu7:.3f}")
        st.caption(f"The two variances differ by the factor $q = {1 - p7:.4f}$. The closer $q$ is to 1, the better the match.")

        rules = pd.DataFrame({
            "Rule of thumb (the textbook notes there is no single accepted rule)": [
                "n ≥ 20 and p ≤ 0.05  (Example 4.18)",
                "n ≥ 25 and p ≤ 0.01  (Chapter Review)",
                "np < 7  (one author's suggestion)",
            ],
            "Met?": [
                "✅" if n7 >= 20 and p7 <= 0.05 else "❌",
                "✅" if n7 >= 25 and p7 <= 0.01 else "❌",
                "✅" if mu7 < 7 else "❌",
            ],
        })
        st.dataframe(rules, width='stretch', hide_index=True)

    with col_a2:
        lo_x = max(0, int(mu7 - 5 * math.sqrt(mu7 + 1)))
        xs7 = list(range(lo_x, hi7 + 1))
        fig_ap = go.Figure()
        fig_ap.add_trace(go.Bar(x=xs7, y=[binom_pmf(k, n7, p7) for k in xs7], name=f"Binomial B({n7}, {p7:.4f})",
                                marker_color=[RED if in_event(q7, k, x7) else BLUE for k in xs7]))
        fig_ap.add_trace(go.Scatter(x=xs7, y=[pois_pmf(k, mu7) for k in xs7], name=f"Poisson P({mu7:.3f})",
                                    mode="lines+markers", line=dict(color=ORANGE, width=3), marker=dict(size=8)))
        fig_ap.update_layout(title="Bars = exact binomial (red = your question). Orange line = Poisson shortcut.", height=380,
                             xaxis=dict(title="x = number of successes", dtick=1 if len(xs7) <= 30 else None),
                             yaxis_title="Probability", legend=dict(orientation="h", y=1.14), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_ap, width='stretch', key="fig_ap")

        digits = len(str(math.comb(n7, x7)))
        st.markdown(f"**Why bother with a shortcut?** The exact binomial needs $\\binom{{{n7}}}{{{x7}}}$, a number with "
                    f"**{digits:,} digits**, multiplied by tiny powers of $p$ and $q$. The Poisson needs only μ = {mu7:.3f}.")
        st.caption("Try it: keep np fixed near 3 and slide n from 10 up to 2,000 (p shrinks as n grows). "
                   "The red bars close in on the orange line. Then pick the counter-example: with p = 0.40 the two never agree, "
                   "because q = 0.60 makes the binomial much narrower than the Poisson.")

# ==========================================
# TAB 8: KEY TERMS (ENGLISH / 繁體中文)
# ==========================================
with tab8:
    st.header("8. Key Terms 中英對照")
    KEY_TERMS = [
        ("Poisson distribution", "卜瓦松分配 / 卜瓦松分布(又譯 泊松分配 / 泊松分布)"),
        ("Poisson experiment", "卜瓦松實驗"),
        ("Poisson process", "卜瓦松過程"),
        ("waiting time distribution", "等候時間分配 / 等候時間分布"),
        ("occurrence / event", "發生(次數) / 事件"),
        ("interval (of time or space)", "區間(時間或空間)"),
        ("average rate", "平均發生率"),
        ("per unit of time", "每單位時間"),
        ("no simultaneous successes", "不會同時發生(無同時成功)"),
        ("independent intervals", "互相獨立的區間"),
        ("probability mass function (PMF)", "機率質量函數"),
        ("probability distribution function", "機率分配函數 / 機率分布函數"),
        ("natural constant e (base of the natural logarithm)", "自然常數 e(自然對數的底數)"),
        ("factorial", "階乘"),
        ("mean", "平均數"),
        ("variance", "變異數"),
        ("standard deviation", "標準差"),
        ("complement", "補集(餘事件)"),
        ("continuous random variable", "連續型隨機變數"),
        ("discrete random variable", "離散型隨機變數"),
        ("approximation", "近似"),
        ("limiting distribution", "極限分配 / 極限分布"),
        ("rule of thumb", "經驗法則"),
    ]
    st.dataframe(pd.DataFrame(KEY_TERMS, columns=["English", "繁體中文"]),
                 width='stretch', hide_index=True, height=38 * (len(KEY_TERMS) + 1) + 3)
