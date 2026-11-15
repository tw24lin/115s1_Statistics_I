import math
from itertools import combinations, permutations, product

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="4.0 Discrete Random Variables", page_icon="🎲", layout="wide")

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


def human_time(seconds):
    """Turn a number of seconds into a phrase a student can feel."""
    if seconds < 60:
        return f"{seconds:,.0f} seconds"
    if seconds < 3600:
        return f"{seconds / 60:,.1f} minutes"
    if seconds < 86400:
        return f"{seconds / 3600:,.1f} hours"
    if seconds < 86400 * 365:
        return f"{seconds / 86400:,.1f} days"
    return f"{seconds / (86400 * 365):,.1f} years"


# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
@st.cache_data
def generate_window_data(n_windows=1000, seed=42):
    """
    Simulates 1,000 three-day trading windows for one stock.
    Each day has a random return; a positive return is an 'Up' day (U), otherwise 'Down' (D).
    The random variable X = number of Up days in the window.
    """
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.012, size=(n_windows, 3))  # symmetric -> P(Up) = 0.5
    up = returns > 0
    df = pd.DataFrame({
        "Window_ID": range(1, n_windows + 1),
        "Day1_Return_%": (returns[:, 0] * 100).round(2),
        "Day2_Return_%": (returns[:, 1] * 100).round(2),
        "Day3_Return_%": (returns[:, 2] * 100).round(2),
        "Outcome": ["".join("U" if u else "D" for u in row) for row in up],
        "x_Up_Days": up.sum(axis=1),
    })
    return df


df = generate_window_data()

# Attrition distribution from the practice set (years a new hire stays). P(x = 4) is the missing cell.
ATTRITION_X = [0, 1, 2, 3, 4, 5, 6]
ATTRITION_P = [0.12, 0.18, 0.30, 0.15, 0.10, 0.10, 0.05]

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("🎲 Intuition Engine: Discrete Random Variables")

st.success("""
**🎯 Core Objective:** A random variable is just a rule that turns a messy outcome into a number you can count.
On this page you will watch outcomes get sorted into numbers, build a probability table that must add up to exactly 1,
and discover why we need a counting formula once the list of outcomes becomes too long to write down.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (1,000 simulated 3-day trading windows)", expanded=False):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(6), width='stretch', hide_index=True)
    with col2:
        st.markdown(f"""
        **Total windows:** {len(df):,}

        **Variables:**
        * **Day returns:** continuous (any decimal)
        * **Outcome:** U = Up day, D = Down day
        * **x_Up_Days:** the *number* of Up days: 0, 1, 2 or 3

        The last column is our discrete random variable.
        """)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Random Variable: X vs x",
    "2. Probability Mass Function (PMF)",
    "3. Counting Formulas",
    "4. Combinational Formula",
    "5. Key Terms 中英對照",
])

# ==========================================
# TAB 1: RANDOM VARIABLE & NOTATION
# ==========================================
with tab1:
    st.header("1. What Is a Random Variable? (Upper case X, lower case x)")
    st.info("💡 **Intuition:** A random variable is a *sorting machine*. Every possible outcome of the experiment goes in, "
            "and a single number comes out. **$X$** (upper case) is the rule written in words. "
            "**$x$** (lower case) is one specific number the rule produced.")

    col_a, col_b = st.columns([1, 1.6])

    with col_a:
        st.markdown("### Set up the experiment")
        n_days = st.slider("Number of trading days in the window:", 1, 5, 3, key="rv_days")
        p_up = st.slider("Probability a single day is an Up day:", 0.10, 0.90, 0.50, 0.05, key="rv_p")

        st.markdown("### The notation")
        st.markdown(f"""
        * **$X$** = *the number of Up days in a {n_days}-day window* → **words**
        * **$x$** = {", ".join(str(i) for i in range(n_days + 1))} → **numbers**
        """)

        x_pick = st.radio("Highlight one value of $x$:", list(range(n_days + 1)), index=min(1, n_days),
                          horizontal=True, key=f"rv_x_{n_days}")

        # Enumerate the complete sample space
        outcomes = ["".join(o) for o in product("UD", repeat=n_days)]
        out_x = [o.count("U") for o in outcomes]
        out_p = [(p_up ** k) * ((1 - p_up) ** (n_days - k)) for k in out_x]
        matching = [o for o, k in zip(outcomes, out_x) if k == x_pick]
        prob_pick = sum(p for p, k in zip(out_p, out_x) if k == x_pick)

        st.markdown(f"**Outcomes that the rule turns into $x = {x_pick}$:**")
        st.markdown(" , ".join(f"`{o}`" for o in matching))
        st.latex(rf"P(X = {x_pick}) = {prob_pick:.4f}")
        if abs(p_up - 0.5) < 1e-9:
            st.markdown(f"All {len(outcomes)} outcomes are equally likely, so we simply count: "
                        f"${len(matching)} / {len(outcomes)} = {prob_pick:.4f}$.")
        else:
            #st.markdown(f"Outcomes are **not** equally likely now, so we add the probability of each of the "
                        #f"{len(matching)} matching outcomes instead of just counting them.")
        
            st.markdown(f"Outcomes are **not** equally likely now, so we add the probability of each of the "
                        f"{len(matching)} matching outcomes instead of just counting them.")

            # Show the calculation: one row per matching outcome, one factor per day
            q_up = 1 - p_up
            each = (p_up ** x_pick) * (q_up ** (n_days - x_pick))
            calc_rows = [{
                "Outcome": o,
                f"Multiply the days (U = {p_up:.2f}, D = {q_up:.2f})":
                    " × ".join(f"{p_up:.2f}" if day == "U" else f"{q_up:.2f}" for day in o),
                "P(outcome)": f"{each:.4f}",
            } for o in matching]
            st.dataframe(pd.DataFrame(calc_rows), width='stretch', hide_index=True)

            if len(matching) <= 4:
                st.latex(rf"P(X = {x_pick}) = " + " + ".join(f"{each:.4f}" for _ in matching)
                         + rf" = \mathbf{{{prob_pick:.4f}}}")
            else:
                st.latex(rf"P(X = {x_pick}) = {len(matching)} \times {each:.4f} = \mathbf{{{prob_pick:.4f}}}")

            st.caption(f"Every matching outcome contains {x_pick} Up day(s) and {n_days - x_pick} Down day(s), "
                       "only in a different order, so each row has the same probability. "
                       "Compare with the 50/50 case: there every outcome in the whole sample space has the same probability, "
                       "which is why simple counting was enough.")
        
    with col_b:
        # Each outcome is a tile, stacked above the number x it is converted into
        stack_height = {}
        xs, ys = [], []
        for k in out_x:
            stack_height[k] = stack_height.get(k, 0) + 1
            xs.append(k)
            ys.append(stack_height[k])
        tile_colors = [ORANGE if k == x_pick else BLUE for k in out_x]

        fig_rv = go.Figure(go.Scatter(
            x=xs, y=ys, mode="markers+text", text=outcomes,
            textfont=dict(color="white", size=12),
            marker=dict(symbol="square", size=52, color=tile_colors, line=dict(color="white", width=1)),
            customdata=out_p, hovertemplate="Outcome %{text}<br>x = %{x}<br>P(outcome) = %{customdata:.4f}<extra></extra>",
        ))
        fig_rv.update_layout(
            title="Every outcome is sorted into the number x it produces",
            xaxis=dict(title="x = number of Up days  (the value of the random variable)", tickmode="linear", dtick=1,
                       range=[-0.6, n_days + 0.6]),
            yaxis=dict(visible=False, range=[0.3, max(stack_height.values()) + 0.7]),
            height=170 + 58 * max(stack_height.values()), margin=dict(t=50, b=40, l=10, r=10), showlegend=False,
        )
        st.plotly_chart(fig_rv, width='stretch', key="fig_rv")
        st.caption("U = Up day, D = Down day. The tiles are the **sample space**. The horizontal axis is **x**. "
                   "Notice the shape of the stacks: it is already the outline of a probability distribution.")

    with st.expander("Why is X called a *discrete* random variable?"):
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            counts = df["x_Up_Days"].value_counts().sort_index()
            fig_disc = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=BLUE, width=0.35))
            fig_disc.update_layout(title="Discrete: number of Up days (simulated data)", height=300,
                                   xaxis=dict(title="x", tickmode="linear", dtick=1), yaxis_title="Windows",
                                   margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_disc, width='stretch', key="fig_disc")
            st.markdown("You can **count** the possible values: 0, 1, 2, 3. There is nothing between 1 and 2. "
                        "A window cannot have 1.5 Up days.")
        with col_d2:
            fig_cont = go.Figure(go.Histogram(x=df["Day1_Return_%"], nbinsx=60, marker_color=GREY))
            fig_cont.update_layout(title="Not discrete: the Day 1 return itself", height=300,
                                   xaxis_title="Return (%)", yaxis_title="Windows", margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_cont, width='stretch', key="fig_cont")
            st.markdown("A return can be 0.31%, 0.312%, 0.3127%... You **measure** it, you cannot list its values. "
                        "That is a continuous variable (a later chapter).")

# ==========================================
# TAB 2: PROBABILITY MASS FUNCTION
# ==========================================
with tab2:
    st.header("2. The Probability Mass Function (PMF)")
    st.info("💡 **Intuition:** You own exactly **100% of probability** and must hand all of it out to the possible values of $x$. "
            "A PMF is the table (or formula) that says how much each value receives. Two rules: "
            "**(1)** every share is between 0 and 1, **(2)** the shares add up to exactly 1.")
    st.caption("Naming note: your textbook calls this a *probability density function* or *probability distribution function* (PDF). "
               "For a discrete random variable the precise name is probability **mass** function (PMF).")

    # ---------- Part A: complete the table ----------
    st.markdown("### A. Complete the table")
    st.markdown("A company tracks attrition. Let $X$ = *the number of years a new hire stays*. "
                "HR lost one number: $P(x = 4)$. Move the slider until the table becomes a legal PMF.")

    col_p1, col_p2 = st.columns([1, 1.6])
    with col_p1:
        p4 = st.slider("Your guess for $P(x = 4)$:", 0.00, 0.30, 0.00, 0.01, key="pmf_p4")
        guess = ATTRITION_P.copy()
        guess[4] = p4
        total = sum(guess)

        table = pd.DataFrame({"x (years)": ATTRITION_X, "P(x)": [f"{v:.2f}" for v in guess]})
        table.loc[4, "P(x)"] = f"{p4:.2f}  ← your guess"
        st.dataframe(table, width='stretch', hide_index=True)

        st.latex(r"\sum P(x) = " + " + ".join(f"{v:.2f}" for v in guess) + rf" = \mathbf{{{total:.2f}}}")
        if abs(total - 1) < 1e-9:
            st.success("**Legal PMF.** All probability is handed out, nothing more and nothing less. "
                       "The missing value had to be $1 - 0.90 = 0.10$.")
        elif total < 1:
            st.warning(f"**Not a PMF yet.** {(1 - total) * 100:.0f}% of the probability has not been given to any value. "
                       "Some new hires would have no outcome at all.")
        else:
            st.error(f"**Impossible.** You handed out {total * 100:.0f}% of probability, more than exists.")

    with col_p2:
        fig_pmf = go.Figure(go.Bar(
            x=ATTRITION_X, y=guess, width=0.5,
            marker_color=[ORANGE if x == 4 else BLUE for x in ATTRITION_X],
            text=[f"{v:.2f}" for v in guess], textposition="outside",
        ))
        fig_pmf.update_layout(title="P(x): how the probability is shared out", height=300,
                              xaxis=dict(title="x = years a new hire stays", tickmode="linear", dtick=1),
                              yaxis=dict(title="P(x)", range=[0, 0.4]), margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_pmf, width='stretch', key="fig_pmf")

        # The "probability budget": same bars laid end to end
        fig_budget = go.Figure()
        for x, v in zip(ATTRITION_X, guess):
            fig_budget.add_trace(go.Bar(y=["Total"], x=[v], orientation="h", name=f"x={x}",
                                        marker_color=ORANGE if x == 4 else BLUE,
                                        marker_line=dict(color="white", width=2),
                                        text=f"x={x}" if v >= 0.04 else "", textposition="inside", showlegend=False))
        fig_budget.add_vline(x=1.0, line_dash="dash", line_color="black", annotation_text="must end exactly here (1.00)")
        fig_budget.update_layout(barmode="stack", height=150, title="The same bars laid end to end",
                                 xaxis=dict(range=[0, 1.25], title="Cumulative probability"),
                                 margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_budget, width='stretch', key="fig_budget")

    st.markdown("---")

    # ---------- Part B: use the table ----------
    st.markdown("### B. Use the finished table to answer questions")
    col_e1, col_e2 = st.columns([1, 1.6])
    with col_e1:
        event = st.radio("Choose the probability question:", [
            "exactly x  →  P(X = x)",
            "at most x  →  P(X ≤ x)",
            "at least x  →  P(X ≥ x)",
            "less than x  →  P(X < x)",
            "more than x  →  P(X > x)",
        ], key="pmf_event")
        x_ev = st.slider("Choose $x$ (years):", 0, 6, 5, key="pmf_xev")

        if "=" in event and "≤" not in event and "≥" not in event:
            chosen, symbol = [x for x in ATTRITION_X if x == x_ev], "="
        elif "≤" in event:
            chosen, symbol = [x for x in ATTRITION_X if x <= x_ev], r"\le"
        elif "≥" in event:
            chosen, symbol = [x for x in ATTRITION_X if x >= x_ev], r"\ge"
        elif "<" in event:
            chosen, symbol = [x for x in ATTRITION_X if x < x_ev], "<"
        else:
            chosen, symbol = [x for x in ATTRITION_X if x > x_ev], ">"

        answer = sum(ATTRITION_P[x] for x in chosen)
        if chosen:
            st.latex(rf"P(X {symbol} {x_ev}) = " + " + ".join(f"{ATTRITION_P[x]:.2f}" for x in chosen)
                     + rf" = \mathbf{{{answer:.2f}}}")
            st.markdown("The values of $x$ are mutually exclusive (a hire cannot stay both 5 and 6 years), "
                        "so we simply **add the highlighted bars**.")
        else:
            st.latex(rf"P(X {symbol} {x_ev}) = 0")
            st.markdown("No value of $x$ satisfies this, so there are no bars to add.")

        mean_x = sum(x * p for x, p in zip(ATTRITION_X, ATTRITION_P))
        st.markdown("**On average, how long does a new hire stay?** Weight each value by its probability:")
        st.latex(rf"\mu = \sum x \cdot P(x) = {mean_x:.2f} \text{{ years}}")

    with col_e2:
        fig_ev = go.Figure(go.Bar(
            x=ATTRITION_X, y=ATTRITION_P, width=0.5,
            marker_color=[RED if x in chosen else GREY for x in ATTRITION_X],
            text=[f"{v:.2f}" for v in ATTRITION_P], textposition="outside",
        ))
        fig_ev.add_vline(x=mean_x, line_dash="dash", line_color="black", annotation_text=f"mean = {mean_x:.2f}")
        fig_ev.update_layout(title="Red bars = the values included in your question", height=380,
                             xaxis=dict(title="x = years a new hire stays", tickmode="linear", dtick=1),
                             yaxis=dict(title="P(x)", range=[0, 0.4]), margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_ev, width='stretch', key="fig_ev")
        st.caption("The dashed line is the balance point of the bars. It does not have to be a whole number, "
                   "even though $x$ itself must be.")

    st.markdown("---")

    # ---------- Part C: PMF vs. reality ----------
    st.markdown("### C. Is the PMF a promise about the next 10 hires?")
    col_s1, col_s2 = st.columns([1, 1.6])
    with col_s1:
        n_hires = st.select_slider("Number of new hires we observe:", [10, 50, 100, 500, 1000, 5000, 20000], value=10,
                                   key="pmf_nhires")
        if st.button("🎲 Hire a different group", key="pmf_resim"):
            st.session_state["pmf_seed"] = st.session_state.get("pmf_seed", 0) + 1
        rng = np.random.default_rng(100 + st.session_state.get("pmf_seed", 0))
        sim = rng.choice(ATTRITION_X, size=n_hires, p=ATTRITION_P)
        freq = [(sim == x).mean() for x in ATTRITION_X]
        gap = max(abs(f - p) for f, p in zip(freq, ATTRITION_P))
        st.metric("Largest gap between observed share and P(x)", f"{gap:.3f}")
        st.markdown("With 10 hires the observed bars jump around every time you press the button. "
                    "Increase the number of hires and they settle onto the PMF. "
                    "The PMF describes the **long run**, not any small group.")
    with col_s2:
        fig_sim = go.Figure()
        fig_sim.add_trace(go.Bar(x=ATTRITION_X, y=ATTRITION_P, name="PMF (theory)", marker_color=GREY))
        fig_sim.add_trace(go.Bar(x=ATTRITION_X, y=freq, name=f"Observed share of {n_hires:,} hires", marker_color=BLUE))
        fig_sim.update_layout(barmode="group", height=340, title="Theory vs. what actually happened",
                              xaxis=dict(title="x = years stayed", tickmode="linear", dtick=1),
                              yaxis=dict(title="Probability / relative frequency", range=[0, 0.6]),
                              legend=dict(orientation="h", y=1.12), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_sim, width='stretch', key="fig_sim")

# ==========================================
# TAB 3: COUNTING FORMULAS
# ==========================================
with tab3:
    st.header("3. Counting Formulas: Probability Without Listing Everything")
    st.info("💡 **Intuition:** A probability is a fraction: *how many outcomes give what I want*, divided by "
            "*how many outcomes exist*. To compute it you never need to **see** the outcomes. You only need to know **how many** there are.")
    st.latex(r"P(A) = \frac{\text{number of ways to get } A}{\text{total number of possible outcomes}}")

    # ---------- Part A: the list explodes ----------
    st.markdown("### A. Why listing the sample space stops working")
    col_c1, col_c2 = st.columns([1, 1.6])
    with col_c1:
        kind = st.radio("Each item can end in:", ["2 ways (stock goes Up or Down)", "6 ways (a six-sided die)"], key="cnt_kind")
        base = 2 if kind.startswith("2") else 6
        k_items = st.slider("Number of stocks / dice:", 1, 20, 3, key="cnt_k")
        total_outcomes = base ** k_items
        st.metric("Outcomes in the sample space", f"{total_outcomes:,}")
        st.metric("Time to write them all (1 per second, no breaks)", human_time(total_outcomes))
        st.latex(rf"{base}^{{{k_items}}} = {total_outcomes:,}")
        st.markdown("Three coins or two dice can be listed by hand (8 and 36 outcomes). Four dice already give 1,296. "
                    "And there are **2,598,960** different 5-card poker hands. We need a shortcut that tells us *how many* without listing.")
    with col_c2:
        ks = list(range(1, 21))
        fig_grow = go.Figure()
        fig_grow.add_trace(go.Scatter(x=ks, y=[base ** k for k in ks], mode="lines+markers", line_color=BLUE, name="Sample space size"))
        fig_grow.add_trace(go.Scatter(x=[k_items], y=[total_outcomes], mode="markers", name="Your choice",
                                      marker=dict(color=RED, size=16)))
        fig_grow.add_hline(y=86400, line_dash="dot", line_color="grey", annotation_text="a full day of writing")
        fig_grow.update_layout(title="Size of the sample space (each gridline is 10 times bigger)", height=380,
                               xaxis=dict(title="Number of stocks / dice", dtick=1),
                               yaxis=dict(title="Number of outcomes", type="log"),
                               legend=dict(orientation="h", y=1.12), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_grow, width='stretch', key="fig_grow")

    st.markdown("---")

    # ---------- Part B: order does not matter ----------
    st.markdown("### B. What exactly are we counting? Unordered groups")
    st.markdown("An analyst must pick a few stocks from a watch-list to form a portfolio. "
                "Buying **A then B** gives the same portfolio as buying **B then A**. "
                "Counting formulas count each *group* once, no matter in which order it was picked.")

    col_o1, col_o2 = st.columns([1, 1.6])
    with col_o1:
        n_list = st.slider("Stocks on the watch-list ($n$):", 3, 6, 4, key="cnt_n")
        x_size = sticky_slider("Stocks in the portfolio ($x$):", 1, 3, 2, "cnt_x")
        tickers = list("ABCDEF")[:n_list]

        groups = list(combinations(tickers, x_size))
        n_ordered = math.perm(n_list, x_size)
        n_groups = len(groups)
        st.metric("Ordered picks (order matters)", n_ordered)
        st.metric(f"Orderings of the same {x_size} stocks", math.factorial(x_size))
        st.metric("Different portfolios (order ignored)", n_groups)
        st.latex(rf"\frac{{{n_ordered}}}{{{math.factorial(x_size)}}} = {n_groups}")

        target = st.radio("Now a probability question: a portfolio is picked at random. "
                          "What is the chance it contains stock...", tickers, horizontal=True, key=f"cnt_target_{n_list}")
        with_target = [g for g in groups if target in g]
        st.latex(rf"P(\text{{contains }} {target}) = \frac{{{len(with_target)}}}{{{n_groups}}} = {len(with_target) / n_groups:.3f}")
        st.markdown("We answered by **counting rows**, top and bottom of the fraction. That is all a counting formula does for us.")

    with col_o2:
        rows = []
        for g in groups:
            rows.append({
                "Portfolio (counted once)": "{" + ", ".join(g) + "}",
                "Orderings that are the SAME portfolio": "   ".join("".join(p) for p in permutations(g)),
                f"Contains {target}?": "✅" if target in g else "",
            })
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True, height=min(38 * (len(rows) + 1) + 3, 500))
        st.caption(f"Each row collapses {math.factorial(x_size)} ordered pick(s) into one unordered group. "
                   "This is like poker: {ace, ace, ace, ace, king} is the same hand in whatever order the cards arrived.")

# ==========================================
# TAB 4: COMBINATIONAL FORMULA
# ==========================================
with tab4:
    st.header("4. The Combinational Formula (\"n choose x\")")
    st.info("💡 **Intuition:** The formula answers one question: *from $n$ different items, how many different groups of size $x$ exist?* "
            "The top counts every ordered way to pick; the $x!$ on the bottom removes the duplicates that differ only by order.")
    st.latex(r"\binom{n}{x} = {}_nC_x = \frac{n!}{x!\,(n-x)!}")
    st.caption("Read: \"n combinatorial x\" or \"n choose x\". The symbol ! is a factorial: 4! = 1·2·3·4 = 24, and by definition 0! = 1. "
               "It is also called the **binomial coefficient**; you will meet it again inside the hypergeometric and binomial formulas.")

    col_f1, col_f2 = st.columns([1, 1.4])
    with col_f1:
        preset = st.selectbox("Start from an example:", [
            "The four aces, taken two at a time (n = 4, x = 2)",
            "Pick 3 stocks from a 10-stock watch-list (n = 10, x = 3)",
            "5-card poker hands from a 52-card deck (n = 52, x = 5)",
        ], key="cmb_preset")
        d_n, d_x = {"The": (4, 2), "Pic": (10, 3), "5-c": (52, 5)}[preset[:3]]
        tag = preset[:3]

        n_c = st.slider("$n$ = number of different items available:", 1, 52, d_n, key=f"cmb_n_{tag}")
        x_c = sticky_slider("$x$ = size of the group:", 0, n_c, d_x, f"cmb_x_{tag}", dep=n_c)
        result = math.comb(n_c, x_c)

        st.markdown("### Step by step")
        st.latex(rf"\binom{{{n_c}}}{{{x_c}}} = \frac{{{n_c}!}}{{{x_c}!\,({n_c}-{x_c})!}} = \frac{{{n_c}!}}{{{x_c}!\;{n_c - x_c}!}}")
        if 0 < x_c <= 8:
            top = r" \cdot ".join(str(n_c - i) for i in range(x_c))
            bottom = r" \cdot ".join(str(i) for i in range(x_c, 0, -1))
            st.markdown(f"Most of ${n_c}!$ cancels against ${n_c - x_c}!$, leaving only {x_c} number(s) on top:")
            st.latex(rf"= \frac{{{top}}}{{{bottom}}} = \frac{{{math.perm(n_c, x_c):,}}}{{{math.factorial(x_c):,}}} = \mathbf{{{result:,}}}")
        else:
            st.latex(rf"= \mathbf{{{result:,}}}")
        st.success(f"There are **{result:,}** different groups of {x_c} that can be formed from {n_c} items.")

        if n_c == 4 and x_c == 2:
            st.markdown("Check it the hard way, with the four aces: "
                        "(♠,♥) (♠,♦) (♠,♣) (♦,♣) (♥,♦) (♥,♣). Six pairs, exactly what the formula says.")
        if x_c != n_c - x_c:
            st.markdown(f"**Symmetry:** choosing {x_c} to keep is the same decision as choosing {n_c - x_c} to leave out, so "
                        rf"$\binom{{{n_c}}}{{{x_c}}} = \binom{{{n_c}}}{{{n_c - x_c}}} = {result:,}$.")

    with col_f2:
        ks = list(range(n_c + 1))
        vals = [math.comb(n_c, k) for k in ks]
        fig_comb = go.Figure(go.Bar(x=ks, y=vals, marker_color=[RED if k == x_c else BLUE for k in ks],
                                    hovertemplate="x = %{x}<br>groups = %{y:,}<extra></extra>"))
        fig_comb.update_layout(title=f"Number of groups for every possible x when n = {n_c}", height=320,
                               xaxis_title="x = size of the group", yaxis_title="Number of different groups",
                               margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_comb, width='stretch', key="fig_comb")
        st.caption("The count is 1 at both ends (take nothing, or take everything) and largest in the middle, "
                   "where there is the most freedom to mix.")

    # ---------- Pascal's Triangle ----------
    st.markdown("### Pascal's Triangle: every answer of the formula in one picture")
    max_row = 12
    if n_c > max_row:
        st.markdown(f"*The triangle is drawn up to row {max_row}. Choose $n \\le {max_row}$ above to see your cell highlighted.*")
    tx, ty, tt, tc = [], [], [], []
    for r in range(max_row + 1):
        for k in range(r + 1):
            tx.append(k - r / 2)
            ty.append(-r)
            tt.append(str(math.comb(r, k)))
            if r == n_c and k == x_c:
                tc.append(RED)
            elif r == n_c - 1 and k in (x_c - 1, x_c):
                tc.append(ORANGE)
            else:
                tc.append("#a6c8e0")
    fig_tri = go.Figure(go.Scatter(x=tx, y=ty, mode="markers+text", text=tt, textfont=dict(size=12, color="black"),
                                   marker=dict(size=34, color=tc), hoverinfo="skip"))
    fig_tri.update_layout(height=520, xaxis=dict(visible=False),
                          yaxis=dict(tickmode="array", tickvals=[-r for r in range(max_row + 1)],
                                     ticktext=[f"n = {r}" for r in range(max_row + 1)], showgrid=False),
                          margin=dict(t=10, b=10, l=0, r=0), showlegend=False)
    st.plotly_chart(fig_tri, width='stretch', key="fig_tri")
    st.markdown("Row $n$, position $x$ (counting from 0 on the left) holds $\\binom{n}{x}$. "
                "The **red** cell is your choice. The two **orange** cells above it always add up to it: "
                "a group either contains the newest item (then pick the other $x-1$ from the old ones) or it does not (pick all $x$ from the old ones).")

# ==========================================
# TAB 5: KEY TERMS (ENGLISH / 繁體中文)
# ==========================================
with tab5:
    st.header("5. Key Terms 中英對照")
    KEY_TERMS = [
        ("random variable", "隨機變數"),
        ("discrete random variable", "離散型隨機變數"),
        ("continuous random variable", "連續型隨機變數"),
        ("experiment / trial", "實驗 / 試驗"),
        ("outcome", "結果(出象)"),
        ("sample space", "樣本空間"),
        ("event", "事件"),
        ("distribution", "分配 / 分布"),
        ("probability distribution", "機率分配 / 機率分布"),
        ("discrete probability distribution", "離散型機率分配 / 離散型機率分布"),
        ("probability mass function (PMF)", "機率質量函數"),
        ("probability density function (PDF)", "機率密度函數"),
        ("probability distribution function", "機率分配函數 / 機率分布函數"),
        ("expected value", "期望值"),
        ("relative frequency", "相對次數"),
        ("law of large numbers", "大數法則"),
        ("counting formula", "計數公式"),
        ("combination", "組合"),
        ("permutation", "排列"),
        ("combinational (combinatorial) formula", "組合公式"),
        ("\"n choose x\"", "n 取 x"),
        ("factorial", "階乘"),
        ("binomial coefficient", "二項式係數"),
        ("Pascal's triangle", "巴斯卡三角形"),
        ("unordered subset", "無序子集"),
    ]
    st.dataframe(pd.DataFrame(KEY_TERMS, columns=["English", "繁體中文"]),
                 width='stretch', hide_index=True, height=38 * (len(KEY_TERMS) + 1) + 3)