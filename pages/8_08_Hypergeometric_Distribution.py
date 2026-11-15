import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="4.1 Hypergeometric Distribution", page_icon="🗂️", layout="wide")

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


def hyper_pmf(x, N, A, n):
    """h(x) = C(A, x) * C(N-A, n-x) / C(N, n).  Returns 0 for impossible x."""
    if x < 0 or x > A or n - x < 0 or n - x > N - A:
        return 0.0
    return math.comb(A, x) * math.comb(N - A, n - x) / math.comb(N, n)


def hyper_support(N, A, n):
    """Smallest and largest number of successes that can physically appear in the sample."""
    return max(0, n - (N - A)), min(n, A)


# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
@st.cache_data
def generate_loan_book(N=50, A=10, seed=42):
    """
    Simulates a bank's loan book of N loans, of which exactly A are non-performing (NPL).
    An auditor will pull loan files from this book WITHOUT putting them back.
    """
    rng = np.random.default_rng(seed)
    status = np.array(["Non-performing"] * A + ["Performing"] * (N - A))
    rng.shuffle(status)
    df = pd.DataFrame({
        "Loan_ID": range(1, N + 1),
        "Sector": rng.choice(["Retail", "Manufacturing", "Property", "Technology"], N),
        "Balance_k": rng.normal(500, 150, N).clip(100, 1000).round(0),
        "Status": status,
    })
    return df


df = generate_loan_book()

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("🗂️ Intuition Engine: The Hypergeometric Distribution")

st.success("""
**🎯 Core Objective:** An auditor pulls loan files out of a cabinet and does **not** put them back.
Every file removed changes what is left, so the chance of finding a bad loan keeps shifting.
You will watch that shifting happen, then build the hypergeometric formula from three simple counts.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (the loan book the auditor samples from)", expanded=False):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(6), width='stretch', hide_index=True)
    with col2:
        st.markdown(f"""
        **Population size ($N$):** {len(df)} loans

        **Group of interest ($A$):** {(df['Status'] == 'Non-performing').sum()} non-performing loans

        **The other group ($N - A$):** {(df['Status'] == 'Performing').sum()} performing loans

        **Random variable:** $X$ = the number of non-performing loans in the auditor's sample
        """)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Hypergeometric Experiment",
    "2. Hypergeometric Probability",
    "3. Simulate It & Test a Claim",
    "4. Key Terms 中英對照",
])

# ==========================================
# TAB 1: THE EXPERIMENT & ITS CHARACTERISTICS
# ==========================================
with tab1:
    st.header("1. The Hypergeometric Experiment and Its Characteristics")
    st.info("💡 **Intuition:** Think of a cabinet of loan files. Each file you pull out is **gone**. "
            "If you just removed a bad loan, there is one fewer bad loan left to find, so your next pull is a little less likely to be bad. "
            "The draws *remember* each other. That is the signature of a hypergeometric experiment.")

    col_x1, col_x2 = st.columns([1, 1.7])

    with col_x1:
        st.markdown("### Build the cabinet")
        N1 = st.select_slider("Loans in the cabinet ($N$):", [20, 30, 40, 50, 60, 80, 100], value=50, key="exp_N")
        A1 = st.slider("Non-performing loans among them ($A$):", 1, 15, 10, key="exp_A")
        n1 = st.slider("Files the auditor pulls ($n$):", 1, 15, 8, key="exp_n")
        replace = st.toggle("Put each file back before the next pull (sampling WITH replacement)", value=False, key="exp_rep")
        if st.button("🎲 Pull a new random sample", key="exp_btn"):
            st.session_state["exp_seed"] = st.session_state.get("exp_seed", 0) + 1

        # ----- carry out the draws one at a time -----
        rng = np.random.default_rng(7 + st.session_state.get("exp_seed", 0))
        is_bad = np.array([True] * A1 + [False] * (N1 - A1))
        rng.shuffle(is_bad)
        draws = rng.choice(N1, size=n1, replace=replace)

        bad_left, loans_left = A1, N1
        log, p_before = [], []
        for i, idx in enumerate(draws, start=1):
            p_next = bad_left / loans_left
            p_before.append(p_next)
            result = "Non-performing" if is_bad[idx] else "Performing"
            log.append({"Pull #": i, "Bad loans left": bad_left, "Files left": loans_left,
                        "P(this pull is bad)": f"{bad_left}/{loans_left} = {p_next:.3f}", "Result": result})
            if not replace:
                loans_left -= 1
                bad_left -= int(is_bad[idx])
        x_obs = int(is_bad[draws].sum())

        st.markdown(f"**This sample:** $x$ = **{x_obs}** non-performing loans out of {n1} files pulled.")

        st.markdown("### The three characteristics")
        st.markdown(f"""
        1. **Two groups only.** Every loan is either non-performing ({A1}) or performing ({N1 - A1}).
        2. **Sampling without replacement.** The probability of success changes with every pull, so the pulls are **not independent**.
        3. **$X$ is discrete.** You can find 0, 1, 2, ... bad loans, never 2.5.
        """)
        if replace:
            st.warning("**Characteristic 2 is now broken.** With replacement the cabinet is identical before every pull, "
                       "so the probability never moves. This is no longer hypergeometric. It is a *binomial* experiment (Section 4.2).")
        else:
            st.success("**All three characteristics hold.** This is a hypergeometric experiment.")

    with col_x2:
        # ----- picture of the cabinet -----
        cols_per_row = 10
        gx = [i % cols_per_row for i in range(N1)]
        gy = [-(i // cols_per_row) for i in range(N1)]
        order = {}
        for i, idx in enumerate(draws, start=1):
            order.setdefault(int(idx), []).append(str(i))
        pulled = [i in order for i in range(N1)]

        fig_cab = go.Figure(go.Scatter(
            x=gx, y=gy, mode="markers+text",
            text=[",".join(order[i]) if i in order else "" for i in range(N1)],
            textfont=dict(color="white", size=11),
            marker=dict(size=30, symbol="square",
                        color=[RED if b else BLUE for b in is_bad],
                        opacity=[1.0 if p else 0.30 for p in pulled],
                        line=dict(color=["black" if p else "white" for p in pulled],
                                  width=[3 if p else 1 for p in pulled])),
            hovertext=[("Non-performing" if b else "Performing") + (" (pulled)" if p else "") for b, p in zip(is_bad, pulled)],
            hoverinfo="text",
        ))
        rows_n = math.ceil(N1 / cols_per_row)
        fig_cab.update_layout(title="The cabinet: red = non-performing, blue = performing. Numbered, outlined files were pulled (in that order).",
                              title_font_size=13, height=110 + 42 * rows_n, showlegend=False,
                              xaxis=dict(visible=False, range=[-0.7, cols_per_row - 0.3]),
                              yaxis=dict(visible=False, range=[-rows_n + 0.3, 0.7]),
                              margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_cab, width='stretch', key="fig_cab")

        # ----- the changing probability -----
        pulls = list(range(1, n1 + 1))
        fig_drift = go.Figure()
        fig_drift.add_trace(go.Scatter(x=pulls, y=p_before, mode="lines+markers", name="P(this pull is a bad loan)",
                                       line=dict(color=RED, width=3), marker=dict(size=10)))
        fig_drift.add_hline(y=A1 / N1, line_dash="dash", line_color="black",
                            annotation_text=f"starting value A/N = {A1}/{N1} = {A1 / N1:.3f}")
        fig_drift.update_layout(title="Probability of a bad loan just before each pull", height=300,
                                xaxis=dict(title="Pull number", dtick=1),
                                yaxis=dict(title="Probability", range=[0, max(0.6, max(p_before) + 0.1)]),
                                legend=dict(orientation="h", y=1.15), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_drift, width='stretch', key="fig_drift")
        st.caption("After a red file is removed the line steps **down** (fewer bad loans remain). "
                   "After a blue file is removed it creeps **up** (same bad loans, fewer files). "
                   "Shrink the cabinet to 20 loans and the steps get big; grow it to 100 and they almost vanish.")

    with st.expander("See the pull-by-pull record"):
        st.dataframe(pd.DataFrame(log), width='stretch', hide_index=True)

# ==========================================
# TAB 2: THE HYPERGEOMETRIC PROBABILITY
# ==========================================
with tab2:
    st.header("2. Hypergeometric Probability")
    st.info("💡 **Intuition:** The formula is only *counting*, used three times. "
            "Count the ways to pick the bad loans you want, count the ways to fill the rest of the sample with good loans, "
            "multiply them, and divide by the number of all possible samples.")
    st.latex(r"h(x) = P(X = x) = \frac{\binom{A}{x}\binom{N-A}{n-x}}{\binom{N}{n}}")
    st.caption("$N$ = population size, $A$ = size of the group of interest, $n$ = sample size, "
               "$x$ = how many of the sample come from the group of interest.")

    SCENARIOS = {
        "Loan audit: bad loans in the auditor's sample": dict(N=50, A=10, n=8, x=2, pop="loans in the book", grp="non-performing loans", smp="files pulled"),
        "Poker: aces in a 5-card hand": dict(N=52, A=4, n=5, x=2, pop="cards in the deck", grp="aces", smp="cards dealt"),
        "Class project: business majors in a group of 9": dict(N=23, A=16, n=9, x=6, pop="students", grp="business majors", smp="students sampled"),
        "Fund selection: tech stocks in a 10-stock portfolio": dict(N=50, A=20, n=10, x=5, pop="stocks in the index", grp="tech stocks", smp="stocks picked"),
    }

    col_h1, col_h2 = st.columns([1, 1.5])
    with col_h1:
        scen = st.selectbox("Choose a scenario:", list(SCENARIOS), key="hp_scen")
        s = SCENARIOS[scen]
        tag = scen[:6]

        N2 = st.slider(f"$N$ = {s['pop']}:", 5, 200, s["N"], key=f"hp_N_{tag}")
        A2 = sticky_slider(f"$A$ = {s['grp']} in the population:", 1, N2 - 1, s["A"], f"hp_A_{tag}", dep=N2)
        n2 = sticky_slider(f"$n$ = {s['smp']}:", 1, N2 - 1, s["n"], f"hp_n_{tag}", dep=N2)
        lo, hi = hyper_support(N2, A2, n2)
        x2 = sticky_slider(f"$x$ = {s['grp']} wanted in the sample:", lo, hi, s["x"], f"hp_x_{tag}", dep=f"{N2}_{A2}_{n2}")

        st.caption(f"With these numbers $x$ can only run from **{lo}** to **{hi}**. "
                   + (f"It cannot be below {lo} because there are only {N2 - A2} items outside the group, not enough to fill all {n2} places. " if lo > 0 else "")
                   + (f"It cannot exceed {hi} because that is all the group contains." if hi == A2 and A2 < n2 else ""))

        question = st.radio("Probability question:", ["exactly x", "at most x", "at least x"], horizontal=True, key="hp_q")

    with col_h2:
        ways_good = math.comb(A2, x2)
        ways_rest = math.comb(N2 - A2, n2 - x2)
        ways_all = math.comb(N2, n2)
        prob = hyper_pmf(x2, N2, A2, n2)

        st.markdown("### Build the formula from three counts")
        m1, m2, m3 = st.columns(3)
        m1.metric(f"(1) Ways to choose {x2} from the {A2} {s['grp']}", f"{ways_good:,}")
        m2.metric(f"(2) Ways to choose the other {n2 - x2} from the {N2 - A2} others", f"{ways_rest:,}")
        m3.metric(f"(3) All possible samples of {n2} from {N2}", f"{ways_all:,}")

        st.latex(rf"P(X = {x2}) = \frac{{\binom{{{A2}}}{{{x2}}}\binom{{{N2 - A2}}}{{{n2 - x2}}}}}{{\binom{{{N2}}}{{{n2}}}}}"
                 rf" = \frac{{(1) \times (2)}}{{(3)}} = \mathbf{{{prob:.4f}}}")

        xs = list(range(0, n2 + 1))
        pm = [hyper_pmf(k, N2, A2, n2) for k in xs]
        if question == "exactly x":
            sel, sym = [k for k in xs if k == x2], "="
        elif question == "at most x":
            sel, sym = [k for k in xs if k <= x2], r"\le"
        else:
            sel, sym = [k for k in xs if k >= x2], r"\ge"
        ans = sum(pm[k] for k in sel)

        fig_h = go.Figure(go.Bar(x=xs, y=pm, marker_color=[RED if k in sel else GREY for k in xs],
                                 hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
        mean_h = n2 * A2 / N2
        fig_h.add_vline(x=mean_h, line_dash="dash", line_color="black", annotation_text=f"expected = n·A/N = {mean_h:.2f}")
        fig_h.update_layout(title=f"The whole distribution of X ({s['grp']} in the sample)", height=330,
                            xaxis=dict(title="x", dtick=1 if n2 <= 30 else None), yaxis_title="P(X = x)",
                            margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_h, width='stretch', key="fig_h")
        st.latex(rf"P(X {sym} {x2}) = \mathbf{{{ans:.4f}}} \quad \text{{(sum of the red bars)}}")

    st.markdown("**What to try:** raise $A$ and watch the whole hill slide right (more bad loans in the cabinet means more in the sample). "
                "Raise $n$ toward $N$ and watch the hill get narrow: if you pull almost every file, there is almost no doubt left about what you will find.")

# ==========================================
# TAB 3: SIMULATION & TESTING A CLAIM
# ==========================================
with tab3:
    st.header("3. Simulate It, Then Use It to Test a Claim")
    st.info("💡 **Intuition:** A probability from the formula is a prediction about the long run. "
            "If we repeat the same random sampling thousands of times, the share of samples showing each $x$ should settle onto $h(x)$. "
            "And if something happened that random sampling almost never produces, we may doubt that the sampling was random.")

    st.markdown("""
    **The story.** A bank says it selects loan applications for *enhanced review* **purely at random**.
    Last month it received 100 applications, 5 of them from one small branch. It selected 20 for enhanced review, and **3** of those came from that branch.
    Is that believable under random selection?
    """)

    col_t1, col_t2 = st.columns([1, 1.6])
    with col_t1:
        N3 = st.slider("Applications received ($N$):", 50, 200, 100, 10, key="tc_N")
        A3 = st.slider("From the small branch ($A$):", 2, 15, 5, key="tc_A")
        n3 = st.slider("Selected for enhanced review ($n$):", 5, 40, 20, key="tc_n")
        lo3, hi3 = hyper_support(N3, A3, n3)
        x3 = sticky_slider("Of those selected, from the small branch ($x$ observed):", lo3, hi3, 3, "tc_x", dep=f"{N3}_{A3}_{n3}")
        reps = st.select_slider("Number of months of truly random selection to simulate:", [50, 200, 1000, 5000, 20000],
                                value=200, key="tc_reps")
        if st.button("🎲 Simulate again", key="tc_btn"):
            st.session_state["tc_seed"] = st.session_state.get("tc_seed", 0) + 1

        rng = np.random.default_rng(11 + st.session_state.get("tc_seed", 0))
        sims = rng.hypergeometric(ngood=A3, nbad=N3 - A3, nsample=n3, size=reps)

        xs3 = list(range(lo3, hi3 + 1))
        pm3 = [hyper_pmf(k, N3, A3, n3) for k in xs3]
        emp3 = [(sims == k).mean() for k in xs3]
        p_exact = hyper_pmf(x3, N3, A3, n3)
        p_tail = sum(hyper_pmf(k, N3, A3, n3) for k in range(x3, hi3 + 1))

        st.latex(rf"P(X = {x3}) = \frac{{\binom{{{A3}}}{{{x3}}}\binom{{{N3 - A3}}}{{{n3 - x3}}}}}{{\binom{{{N3}}}{{{n3}}}}} = \mathbf{{{p_exact:.4f}}}")
        st.latex(rf"P(X \ge {x3}) = \mathbf{{{p_tail:.4f}}}")
        c1, c2 = st.columns(2)
        c1.metric(f"Simulated months with exactly {x3}", f"{(sims == x3).mean():.1%}")
        c2.metric(f"Simulated months with {x3} or more", f"{(sims >= x3).mean():.1%}")

    with col_t2:
        fig_t = go.Figure()
        fig_t.add_trace(go.Bar(x=xs3, y=pm3, name="Formula h(x)", marker_color=[RED if k >= x3 else GREY for k in xs3]))
        fig_t.add_trace(go.Scatter(x=xs3, y=emp3, name=f"Share of {reps:,} simulated months", mode="markers",
                                   marker=dict(color="black", size=12, symbol="diamond")))
        fig_t.update_layout(title="If selection really is random, this is how often each x should occur", height=400,
                            xaxis=dict(title="x = selected applications from the small branch", dtick=1),
                            yaxis_title="Probability / share of months",
                            legend=dict(orientation="h", y=1.12), margin=dict(t=60, b=0, l=0, r=0))
        st.plotly_chart(fig_t, width='stretch', key="fig_t")
        st.caption("Bars = the formula. Diamonds = what the simulation produced. With only 50 months the diamonds miss the bars; "
                   "with 20,000 they sit on top of them. Red bars = results at least as extreme as what was observed.")

        if p_tail < 0.05:
            st.error(f"**Verdict:** Under truly random selection, {x3} or more from this branch would happen in only about "
                     f"**{p_tail:.1%}** of months. That is rare enough to question the bank's claim. "
                     "It is not proof, because rare things do happen, but it is a reason to look closer.")
        else:
            st.success(f"**Verdict:** Under truly random selection, {x3} or more from this branch happens in about "
                       f"**{p_tail:.1%}** of months. That is not unusual, so this result gives no reason to doubt the bank's claim.")

# ==========================================
# TAB 4: KEY TERMS (ENGLISH / 繁體中文)
# ==========================================
with tab4:
    st.header("4. Key Terms 中英對照")
    KEY_TERMS = [
        ("hypergeometric distribution", "超幾何分配 / 超幾何分布"),
        ("hypergeometric experiment", "超幾何實驗"),
        ("population", "母體"),
        ("sample", "樣本"),
        ("population size / sample size", "母體大小 / 樣本大小"),
        ("group of interest", "關注的群體"),
        ("sampling without replacement", "不放回抽樣(取出不放回)"),
        ("sampling with replacement", "放回抽樣(取出放回)"),
        ("independent / not independent", "獨立 / 不獨立"),
        ("random selection", "隨機抽選"),
        ("combination", "組合"),
        ("discrete random variable", "離散型隨機變數"),
    ]
    st.dataframe(pd.DataFrame(KEY_TERMS, columns=["English", "繁體中文"]),
                 width='stretch', hide_index=True, height=38 * (len(KEY_TERMS) + 1) + 3)