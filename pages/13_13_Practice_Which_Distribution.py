import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="Chapter 4 Practice: Which Distribution?", page_icon="🧩", layout="wide")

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
# SHARED COLOURS & PROBABILITY HELPERS
# ==========================================
BLUE, ORANGE, RED, GREEN, GREY = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#c7c7c7"


def log_comb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hyper_pmf(x, N, A, n):
    if x < 0 or x > A or n - x < 0 or n - x > N - A:
        return 0.0
    return math.exp(log_comb(A, x) + log_comb(N - A, n - x) - log_comb(N, n))


def binom_pmf(x, n, p):
    if x < 0 or x > n:
        return 0.0
    return math.exp(log_comb(n, x) + x * math.log(p) + (n - x) * math.log(1 - p))


def binom_cdf(x, n, p):
    return sum(binom_pmf(k, n, p) for k in range(0, int(min(x, n)) + 1)) if x >= 0 else 0.0


def geom_pmf(x, p):
    """Case I: first success on trial x."""
    return ((1 - p) ** (x - 1)) * p if x >= 1 else 0.0


def pois_pmf(x, mu):
    if x < 0:
        return 0.0
    return math.exp(x * math.log(mu) - mu - math.lgamma(x + 1))


def pois_cdf(x, mu):
    return sum(pois_pmf(k, mu) for k in range(0, int(x) + 1)) if x >= 0 else 0.0


def bars(xs, ps, red, title, xlab, key, extra=None):
    """Bar chart of a distribution; red bars are the event asked about. `extra` = (name, values) overlaid as a line."""
    fig = go.Figure(go.Bar(x=xs, y=ps, marker_color=[RED if k in red else GREY for k in xs], name="Probability",
                           hovertemplate="x = %{x}<br>P = %{y:.4f}<extra></extra>"))
    if extra is not None:
        fig.add_trace(go.Scatter(x=xs, y=extra[1], name=extra[0], mode="lines+markers", line=dict(color=ORANGE, width=3)))
    fig.update_layout(title=title, height=300, xaxis=dict(title=xlab, dtick=1 if len(xs) <= 30 else None),
                      yaxis_title="P(X = x)", showlegend=extra is not None,
                      legend=dict(orientation="h", y=1.18), margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig, width='stretch', key=key)


def why(items):
    """Show the 'why this distribution' checklist."""
    st.markdown("**Why this distribution?**")
    st.markdown("\n".join(f"- ✅ {t}" for t in items))


DIST = [
    "PMF table (probabilities are given)",
    "Counting (combinations)",
    "Hypergeometric",
    "Hypergeometric, approximated by Binomial",
    "Binomial",
    "Binomial, approximated by Poisson",
    "Geometric, Case I (trials until first success)",
    "Geometric, Case II (failures before first success)",
    "Poisson",
]

# ==========================================
# WORKED SOLUTIONS (one function per question part)
# Every number is computed here, never typed in by hand.
# ==========================================


def sol_pmf_products(key):
    xs, known = [0, 1, 2, 3, 4], {0: 0.10, 1: 0.35, 2: 0.30, 4: 0.05}
    p3 = 1 - sum(known.values())
    ps = [known.get(x, p3) for x in xs]
    why(["The probabilities are given in a table, so no named distribution (and no formula) is needed.",
         "$X$ = the number of products a customer holds; $x = 0, 1, 2, 3, 4$."])
    st.markdown("**(a) Missing value:** the probabilities must add up to 1.")
    st.latex(rf"P(X = 3) = 1 - (0.10 + 0.35 + 0.30 + 0.05) = \mathbf{{{p3:.2f}}}")
    st.markdown("**(b) At least two products:** add the bars for 2, 3 and 4.")
    st.latex(rf"P(X \ge 2) = 0.30 + {p3:.2f} + 0.05 = \mathbf{{{0.30 + p3 + 0.05:.2f}}}")
    mean = sum(x * p for x, p in zip(xs, ps))
    st.markdown("**(c) Mean:** weight each value by its probability.")
    st.latex(r"\mu = " + " + ".join(f"{x}({p:.2f})" for x, p in zip(xs, ps)) + rf" = \mathbf{{{mean:.2f}}}")
    bars(xs, ps, [2, 3, 4], "Red bars: P(X ≥ 2)", "x = products held", key)


def sol_guess_stocks(key):
    n, p = 10, 0.5
    ans = 1 - binom_cdf(6, n, p)
    why(["Fixed number of trials: 10 stocks.", "Two outcomes per stock: right or wrong.",
         "A random guess is right with the same $p = 0.5$ every time, independently."])
    st.latex(r"X \sim B(10, 0.5), \quad X = \text{number of correct calls}, \quad x = 0, 1, \dots, 10")
    st.markdown("\"At least 70%\" of 10 means 7 or more.")
    st.latex(r"P(X \ge 7) = \sum_{x=7}^{10} \binom{10}{x}0.5^{x}0.5^{10-x} = "
             + " + ".join(f"{binom_pmf(k, n, p):.4f}" for k in range(7, 11)) + rf" = \mathbf{{{ans:.4f}}}")
    st.markdown(f"Pure guessing reaches 70% about **{ans:.0%}** of the time, so one good week is weak evidence of skill.")
    bars(list(range(11)), [binom_pmf(k, n, p) for k in range(11)], range(7, 11), "B(10, 0.5): red = 7 or more correct",
         "x = correct calls", key)


def sol_fraud_flags(key):
    mu = 4.5
    p2, p_gt6 = pois_pmf(2, mu), 1 - pois_cdf(6, mu)
    why(["We count occurrences (flagged transactions) in an interval of time (one hour).",
         "There is a known average rate, μ = 4.5 per hour, and no fixed number of trials.",
         "$x = 0, 1, 2, \\dots$ with no upper limit."])
    st.latex(r"X \sim P(4.5)")
    st.latex(rf"P(X = 2) = \frac{{4.5^{{2}} e^{{-4.5}}}}{{2!}} = \mathbf{{{p2:.4f}}}")
    st.latex(rf"P(X > 6) = 1 - P(X \le 6) = 1 - {pois_cdf(6, mu):.4f} = \mathbf{{{p_gt6:.4f}}}")
    st.latex(rf"\sigma = \sqrt{{4.5}} = {math.sqrt(mu):.3f}")
    xs = list(range(16))
    bars(xs, [pois_pmf(k, mu) for k in xs], [k for k in xs if k > 6], "P(4.5): red = more than 6 (the tail continues)",
         "x = flags in one hour", key)


def sol_portfolio_combos(key):
    total, with_a, with_ab = math.comb(12, 4), math.comb(11, 3), math.comb(10, 2)
    why(["Order does not matter: {A, B, C, D} is the same portfolio in any order.",
         "We only need *how many* groups exist, so the combinational formula does the job."])
    st.latex(rf"\text{{(a)}}\quad \binom{{12}}{{4}} = \frac{{12!}}{{4!\,8!}} = \mathbf{{{total}}} \text{{ portfolios}}")
    st.markdown("**(b)** Portfolios containing Stock A: A is already in, choose the other 3 from the remaining 11.")
    st.latex(rf"P(\text{{A included}}) = \frac{{\binom{{11}}{{3}}}}{{\binom{{12}}{{4}}}} = \frac{{{with_a}}}{{{total}}} = \mathbf{{{with_a / total:.4f}}}")
    st.markdown("**(c)** Portfolios containing both A and B: choose the other 2 from the remaining 10.")
    st.latex(rf"P(\text{{A and B}}) = \frac{{\binom{{10}}{{2}}}}{{\binom{{12}}{{4}}}} = \frac{{{with_ab}}}{{{total}}} = \mathbf{{{with_ab / total:.4f}}}")
    st.caption("Check (b) by intuition: each portfolio holds 4 of the 12 stocks, so any one stock is in 4/12 = 1/3 of them.")


def sol_sales_calls(key):
    p = 0.15
    p5, p_gt6 = geom_pmf(5, p), (1 - p) ** 6
    why(["The rep repeats the same call until the **first** sale, then stops.",
         "Each call is independent with the same $p = 0.15$.",
         "$X$ counts the calls **including** the successful one, so this is Case I; $x = 1, 2, 3, \\dots$"])
    st.latex(r"X \sim G(0.15)")
    st.latex(rf"P(X = 5) = 0.85^{{4}} \times 0.15 = \mathbf{{{p5:.4f}}}")
    st.latex(rf"P(X > 6) = 0.85^{{6}} = \mathbf{{{p_gt6:.4f}}} \quad \text{{(the first 6 calls all fail)}}")
    st.latex(rf"\mu = \frac{{1}}{{0.15}} = {1 / p:.2f} \text{{ calls}} \qquad \sigma = \frac{{\sqrt{{0.85}}}}{{0.15}} = {math.sqrt(1 - p) / p:.2f}")
    xs = list(range(1, 26))
    bars(xs, [geom_pmf(k, p) for k in xs], [5], "G(0.15): red = first sale on call 5", "x = call of the first sale", key)


def sol_invoice_audit(key):
    N, A, n = 40, 6, 8
    p2, p0 = hyper_pmf(2, N, A, n), hyper_pmf(0, N, A, n)
    why(["Two groups: invoices with errors (6) and without (34).",
         "Sampling **without replacement**: an invoice is not checked twice, so the chance changes after every pick.",
         f"The sample is $8/40 = {n / N:.0%}$ of the population, far above 10%, so the binomial shortcut is **not** safe."])
    st.latex(r"X = \text{number of invoices with errors in the sample}, \quad x = 0, 1, \dots, 6")
    st.latex(rf"P(X = 2) = \frac{{\binom{{6}}{{2}}\binom{{34}}{{6}}}}{{\binom{{40}}{{8}}}} = \frac{{{math.comb(6, 2)} \times {math.comb(34, 6):,}}}{{{math.comb(40, 8):,}}} = \mathbf{{{p2:.4f}}}")
    st.latex(rf"P(X \ge 1) = 1 - P(X = 0) = 1 - {p0:.4f} = \mathbf{{{1 - p0:.4f}}}")
    st.latex(rf"\text{{Expected errors}} = \frac{{nA}}{{N}} = \frac{{8 \times 6}}{{40}} = {n * A / N:.1f}")
    xs = list(range(7))
    bars(xs, [hyper_pmf(k, N, A, n) for k in xs], [2], "Hypergeometric (40, 6, 8): red = exactly 2", "x = invoices with errors", key)


def sol_notation(key):
    st.markdown("**Correct:** *X = the number of up days in the week; x can be 0, 1, 2, 3, 4 or 5.*")
    st.markdown("- Upper-case **X** is the random variable, described **in words**.\n"
                "- Lower-case **x** is a **number**, one value X can take. We only learn which x happened after the week ends.\n"
                "- \"X = 3\" mixes the two: it describes one outcome, not the variable. \"X = 0.55\" confuses X with a probability.")


def sol_notation_dist(key):
    n, p = 5, 0.55
    why(["Fixed number of trials: 5 trading days.", "Two outcomes per day: up or not up.",
         "Same $p = 0.55$ every day, days independent."])
    st.latex(rf"X \sim B(5, 0.55) \qquad P(X = 3) = \binom{{5}}{{3}}0.55^{{3}}0.45^{{2}} = \mathbf{{{binom_pmf(3, n, p):.4f}}}")
    xs = list(range(6))
    bars(xs, [binom_pmf(k, n, p) for k in xs], [3], "B(5, 0.55): red = exactly 3 up days", "x = up days", key)


def sol_losing_trades(key):
    p = 0.40
    why(["Trades are repeated until the **first** winning trade.", "Each trade wins with the same $p = 0.40$, independently.",
         "$X$ counts only the **losing** trades **before** the win, so this is Case II; $x = 0, 1, 2, \\dots$"])
    st.latex(r"P(X = x) = (1-p)^{x}p")
    st.latex(rf"P(X = 3) = 0.60^{{3}} \times 0.40 = \mathbf{{{0.6 ** 3 * 0.4:.4f}}}")
    st.latex(rf"\mu = \frac{{1-p}}{{p}} = \frac{{0.60}}{{0.40}} = \mathbf{{{0.6 / 0.4:.2f}}} \qquad \sigma = \frac{{\sqrt{{0.60}}}}{{0.40}} = {math.sqrt(0.6) / 0.4:.3f}")
    st.caption("Compare Case I: trials until the first win would have mean 1/p = 2.5, exactly 1 more (the winning trade itself).")
    xs = list(range(0, 12))
    bars(xs, [(1 - p) ** k * p for k in xs], [3], "Case II, p = 0.40: red = 3 losses before the first win", "x = losing trades", key)


def sol_call_centre(key):
    mu = 48 * 15 / 480
    ans = 1 - pois_cdf(3, mu)
    why(["Calls are occurrences in an interval of time, with a known average rate and no fixed number of trials.",
         "The interval in the question (15 minutes) differs from the one in the data (8 hours), so **rescale μ first**."])
    st.latex(rf"\mu = 48 \times \frac{{15}}{{480}} = \mathbf{{{mu:.2f}}} \text{{ calls per 15 minutes}} \qquad X \sim P({mu:.2f})")
    st.latex(rf"P(X > 3) = 1 - P(X \le 3) = 1 - \left(" + " + ".join(f"{pois_pmf(k, mu):.4f}" for k in range(4))
             + rf"\right) = \mathbf{{{ans:.4f}}}")
    xs = list(range(11))
    bars(xs, [pois_pmf(k, mu) for k in xs], [k for k in xs if k > 3], f"P({mu:.2f}): red = more than 3 calls", "x = calls in 15 minutes", key)


def sol_board(key):
    N, A, n = 12, 4, 9
    why(["Two groups: 4 external and 8 internal candidates; we count the external ones.",
         "Directors are picked **without replacement** (nobody gets two seats)."])
    st.markdown("**(a) Values of X:** the board has 9 seats but only 8 internal candidates, so **at least 1** seat must go to an "
                "external candidate. At most all 4 external candidates are chosen. So $x = 1, 2, 3, 4$ (0 is impossible).")
    st.latex(rf"\text{{(b)}}\quad \frac{{nA}}{{N}} = \frac{{9 \times 4}}{{12}} = \mathbf{{{n * A / N:.0f}}} \text{{ external directors expected}}")
    st.latex(rf"\text{{(c)}}\quad P(X = 4) = \frac{{\binom{{4}}{{4}}\binom{{8}}{{5}}}}{{\binom{{12}}{{9}}}} = \frac{{{math.comb(8, 5)}}}{{{math.comb(12, 9)}}} = \mathbf{{{hyper_pmf(4, N, A, n):.4f}}}")
    xs = list(range(0, 5))
    bars(xs, [hyper_pmf(k, N, A, n) for k in xs], [4], "Hypergeometric (12, 4, 9): note P(X = 0) = 0", "x = external directors", key)


def sol_loan_defaults(key):
    n, p = 15, 0.08
    ans = binom_cdf(1, n, p)
    why(["Fixed number of trials: 15 loans.", "Two outcomes per loan: default or repay.",
         "Loans default independently with the same $p = 0.08$."])
    st.latex(r"X \sim B(15, 0.08)")
    st.latex(rf"P(X \le 1) = 0.92^{{15}} + \binom{{15}}{{1}}0.08 \times 0.92^{{14}} = {binom_pmf(0, n, p):.4f} + {binom_pmf(1, n, p):.4f} = \mathbf{{{ans:.4f}}}")
    st.latex(rf"\mu = np = {n * p:.1f} \qquad \sigma = \sqrt{{npq}} = \sqrt{{15 \times 0.08 \times 0.92}} = {math.sqrt(n * p * (1 - p)):.4f}")
    xs = list(range(8))
    bars(xs, [binom_pmf(k, n, p) for k in xs], [0, 1], "B(15, 0.08): red = at most 1 default", "x = defaults", key)


def sol_trade_log(key):
    n, p = 20, 29 / 192
    why(["\"A trade may be picked more than once\" means sampling **with replacement**.",
         f"So every pick has the same chance $p = 29/192 = {p:.4f}$, and picks are independent.",
         "Fixed number of picks, $n = 20$: binomial, even though the log is small."])
    st.latex(rf"X \sim B\left(20, \tfrac{{29}}{{192}}\right) \qquad \mu = 20 \times \tfrac{{29}}{{192}} = \mathbf{{{n * p:.2f}}}")
    st.latex(rf"P(X < 10) = P(X \le 9) = \mathbf{{{binom_cdf(9, n, p):.4f}}}")
    st.latex(rf"P(X = 20) = \left(\tfrac{{29}}{{192}}\right)^{{20}} \approx {p ** 20:.1e} \quad \text{{(practically impossible)}}")
    st.caption("If each trade could be picked at most once, the same question would be hypergeometric with N = 192, A = 29, n = 20.")
    xs = list(range(0, 13))
    bars(xs, [binom_pmf(k, n, p) for k in xs], list(range(10)), "B(20, 0.151): red = fewer than 10", "x = flagged trades picked", key)


def sol_memoryless(key):
    p = 0.25
    ans = 1 - (1 - p) ** 2
    why(["We wait for the **first** signal, one trading day at a time.",
         "Each day has the same chance $p = 0.25$, independently, so the geometric applies.",
         "The geometric is **memoryless**: 10 quiet days change nothing about the days ahead."])
    st.latex(r"P(X \le 12 \mid X > 10) = P(X \le 2)")
    st.latex(rf"P(X \le 2) = 1 - 0.75^{{2}} = \mathbf{{{ans:.4f}}}")
    st.markdown(f"The colleague's feeling that a signal is \"overdue\" is wrong: the chance over the next two days is {ans:.1%}, "
                "exactly the same as for a fresh start.")
    xs = list(range(1, 13))
    bars(xs, [geom_pmf(k, p) for k in xs], [1, 2], "G(0.25), counted from today: red = signal within 2 days", "x = days from today", key)


def sol_windshield(key):
    mu = 0.8
    ans = pois_cdf(2, mu)
    why(["Glass area is continuous; the number of dots on one windshield is a discrete count.",
         "Dots occur at a known average rate (0.8 per windshield) and independently.",
         "No fixed number of trials and no upper limit: Poisson."])
    st.latex(r"X \sim P(0.8)")
    st.latex(rf"P(X < 3) = P(0) + P(1) + P(2) = " + " + ".join(f"{pois_pmf(k, mu):.4f}" for k in range(3)) + rf" = \mathbf{{{ans:.4f}}}")
    st.markdown(f"About **{1 - ans:.1%}** of windshields would be rejected.")
    xs = list(range(8))
    bars(xs, [pois_pmf(k, mu) for k in xs], [0, 1, 2], "P(0.8): red = fewer than 3 dots (windshield passes)", "x = dots per windshield", key)


def sol_accounts(key):
    N, A, n = 10000, 300, 50
    p = A / N
    exact, approx = hyper_pmf(2, N, A, n), binom_pmf(2, n, p)
    why(["Strictly, sampling 50 accounts **without replacement** from 10,000 is hypergeometric.",
         f"But $n/N = 50/10{{,}}000 = {n / N:.1%}$, far below 10%, so removing 50 accounts barely changes the 3% rate.",
         "So the binomial with $p = A/N = 0.03$ is an excellent approximation."])
    st.latex(rf"\text{{Exact: }} h(2) = \frac{{\binom{{300}}{{2}}\binom{{9700}}{{48}}}}{{\binom{{10000}}{{50}}}} = \mathbf{{{exact:.4f}}}")
    st.latex(rf"\text{{Approximation: }} B(50, 0.03):\; \binom{{50}}{{2}}0.03^{{2}}0.97^{{48}} = \mathbf{{{approx:.4f}}}")
    st.markdown(f"The two answers differ by only **{abs(exact - approx):.4f}**.")
    xs = list(range(9))
    bars(xs, [hyper_pmf(k, N, A, n) for k in xs], [2], "Bars: exact hypergeometric. Line: binomial approximation",
         "x = delinquent accounts in the sample", key, extra=("Binomial B(50, 0.03)", [binom_pmf(k, n, p) for k in xs]))


def sol_payments(key):
    n, p = 2000, 0.001
    mu = n * p
    exact, approx = binom_cdf(3, n, p), pois_cdf(3, mu)
    why(["Strictly binomial: 2,000 independent payments, each with an error with the same $p = 0.001$.",
         "But $n$ is very large and $p$ is very small, so the Poisson with $\\mu = np$ is an excellent shortcut.",
         "It avoids huge combinations like $\\binom{2000}{3}$."])
    st.latex(rf"\mu = np = 2000 \times 0.001 = {mu:.0f}")
    st.latex(rf"\text{{Exact binomial: }} P(X \le 3) = \mathbf{{{exact:.4f}}}")
    st.latex(rf"\text{{Poisson: }} P(X \le 3) = e^{{-2}}\left(1 + 2 + \frac{{2^2}}{{2!}} + \frac{{2^3}}{{3!}}\right) = \mathbf{{{approx:.4f}}}")
    st.markdown(f"Difference: **{abs(exact - approx):.4f}**. Also note $npq = {mu * (1 - p):.3f} \\approx np = {mu:.0f}$: the spreads match.")
    xs = list(range(10))
    bars(xs, [binom_pmf(k, n, p) for k in xs], [0, 1, 2, 3], "Bars: exact binomial. Line: Poisson approximation",
         "x = payment errors", key, extra=("Poisson P(2)", [pois_pmf(k, mu) for k in xs]))


def sol_ipo_a(key):
    n, p = 10, 0.30
    ans = 1 - binom_cdf(3, n, p)
    why(["Fixed number of pitches: 10.", "Each investor orders or not, with the same $p = 0.30$, independently."])
    st.latex(rf"X \sim B(10, 0.30) \qquad P(X \ge 4) = 1 - P(X \le 3) = \mathbf{{{ans:.4f}}}")
    xs = list(range(11))
    bars(xs, [binom_pmf(k, n, p) for k in xs], range(4, 11), "B(10, 0.30): red = 4 or more orders", "x = investors who order", key)


def sol_ipo_b(key):
    p = 0.30
    ans = 1 - (1 - p) ** 3
    why(["The team keeps pitching until the **first** order, then stops.",
         "$X$ counts pitches including the successful one: Case I."])
    st.latex(rf"X \sim G(0.30) \qquad P(X \le 3) = 1 - 0.70^{{3}} = \mathbf{{{ans:.4f}}} \qquad \mu = \tfrac{{1}}{{0.30}} = {1 / p:.2f}")
    xs = list(range(1, 13))
    bars(xs, [geom_pmf(k, p) for k in xs], [1, 2, 3], "G(0.30): red = first order within 3 pitches", "x = pitch of the first order", key)


def sol_ipo_c(key):
    mu = 3.0
    why(["Orders arrive in continuous time; we count them in one hour.",
         "Known average rate (3 per hour), no list of trials: Poisson."])
    st.latex(rf"X \sim P(3) \qquad P(X = 0) = e^{{-3}} = \mathbf{{{pois_pmf(0, mu):.4f}}}")
    st.markdown("Same investors, same 30%. What changes the distribution is **the question**: a fixed number of pitches (binomial), "
                "waiting for the first success (geometric), or counting arrivals in time (Poisson).")
    xs = list(range(11))
    bars(xs, [pois_pmf(k, mu) for k in xs], [0], "P(3): red = no orders in the hour", "x = orders in one hour", key)


# ==========================================
# THE QUESTION BANK
# ==========================================
QUESTIONS = [
    dict(title="Products per customer", setting="Fintech app",
         story="A fintech app records how many of its products (savings, card, loan, insurance) each customer holds:\n\n"
               "| x | 0 | 1 | 2 | 3 | 4 |\n|---|---|---|---|---|---|\n| P(x) | 0.10 | 0.35 | 0.30 | ? | 0.05 |\n\n"
               "(a) Find $P(X = 3)$. (b) Find the probability a customer holds at least two products. (c) Find the mean.",
         parts=[dict(ask="Which tool do you need?", correct=DIST[0], solve=sol_pmf_products,
                     hint="Is a formula needed at all, or is the distribution already written down for you?")]),
    dict(title="Guessing stock directions", setting="Investment newsletter",
         story="A newsletter writer, with no real skill, randomly predicts whether each of 10 stocks will go up or down this week. "
               "What is the probability that at least 70% of the predictions are correct?",
         parts=[dict(ask="Which distribution?", correct=DIST[4], solve=sol_guess_stocks,
                     hint="Is the number of trials fixed? Does the chance of a correct call change from stock to stock?")]),
    dict(title="Fraud flags", setting="Bank fraud desk",
         story="A bank's fraud system flags on average 4.5 transactions per hour. Find the probability that it flags "
               "(a) exactly 2 transactions in an hour and (b) more than 6 in an hour.",
         parts=[dict(ask="Which distribution?", correct=DIST[8], solve=sol_fraud_flags,
                     hint="Is there a fixed number of trials, or are you counting events in a window of time?")]),
    dict(title="Building a portfolio", setting="Asset management",
         story="An analyst must choose 4 stocks from a shortlist of 12. (a) How many different portfolios are possible? "
               "(b) If the 4 are chosen at random, what is the chance Stock A is included? (c) Both Stock A and Stock B?",
         parts=[dict(ask="Which tool do you need?", correct=DIST[1], solve=sol_portfolio_combos,
                     hint="Does the order in which the stocks are chosen matter?")]),
    dict(title="Cold calls", setting="Insurance sales",
         story="An insurance agent makes cold calls; each call ends in a sale with probability 0.15, independently. "
               "The agent stops at the first sale. Find the probability that the first sale is on the 5th call, "
               "the probability that more than 6 calls are needed, and the expected number of calls.",
         parts=[dict(ask="Which distribution?", correct=DIST[6], solve=sol_sales_calls,
                     hint="Is the number of calls fixed in advance? Does X include the call that makes the sale?")]),
    dict(title="Invoice audit", setting="Accounting firm",
         story="A client has 40 invoices this quarter, 6 of which contain errors. An auditor examines 8 different invoices chosen at random. "
               "Find the probability that exactly 2 of them contain errors, and that at least 1 does.",
         parts=[dict(ask="Which distribution?", correct=DIST[2], solve=sol_invoice_audit,
                     hint="Is an invoice ever checked twice? How big is the sample compared with the population?")]),
    dict(title="X or x?", setting="Stock market",
         story="A stock is observed for one 5-day trading week. Let the random variable count the days on which the stock closes up.",
         parts=[dict(ask="Which statement uses the notation correctly?",
                     options=["X = 3",
                              "X = the number of up days in the week; x can be 0, 1, 2, 3, 4 or 5",
                              "x = the number of up days in the week; X can be 0, 1, 2, 3, 4 or 5",
                              "X = 0.55"],
                     correct="X = the number of up days in the week; x can be 0, 1, 2, 3, 4 or 5", solve=sol_notation,
                     hint="Which letter is written in words, and which one is a number?"),
                dict(ask="If each day closes up with probability 0.55, independently, which distribution does X follow? Find P(X = 3).",
                     correct=DIST[4], solve=sol_notation_dist, hint="Count the trials. Is that number fixed?")]),
    dict(title="Losing streak", setting="Day trading",
         story="A day trader's trades win with probability 0.40, independently. Let X be the number of **losing** trades before "
               "the first winning trade. Find $P(X = 3)$ and the mean of X.",
         parts=[dict(ask="Which distribution?", correct=DIST[7], solve=sol_losing_trades,
                     hint="Does X count the winning trade itself?")]),
    dict(title="Call centre in 15 minutes", setting="Bank call centre",
         story="A bank's call centre receives on average 48 calls during an 8-hour shift. "
               "What is the probability of more than 3 calls in a 15-minute period?",
         parts=[dict(ask="Which distribution?", correct=DIST[8], solve=sol_call_centre,
                     hint="Which interval does the question ask about? Is it the same as the one in the data?")]),
    dict(title="Board seats", setting="Corporate governance",
         story="A board of 9 directors is chosen at random from 8 internal and 4 external candidates. Let X = the number of external directors. "
               "(a) What values can X take? (b) How many external directors are expected? (c) Find P(X = 4).",
         parts=[dict(ask="Which distribution?", correct=DIST[2], solve=sol_board,
                     hint="Can a candidate get two seats? Is X = 0 really possible?")]),
    dict(title="Small-business loans", setting="Commercial bank",
         story="A bank grants 15 small-business loans. Each defaults with probability 0.08, independently of the others. "
               "Find the probability of at most one default, and the mean and standard deviation of the number of defaults.",
         parts=[dict(ask="Which distribution?", correct=DIST[4], solve=sol_loan_defaults,
                     hint="Fixed number of loans? Same chance for each? Independent?")]),
    dict(title="Compliance spot checks", setting="Brokerage compliance",
         story="A trade log has 192 trades, 29 of which have documentation issues. A compliance officer picks 20 trades at random; "
               "**a trade may be picked more than once.** Find the expected number of flagged trades picked and P(fewer than 10).",
         parts=[dict(ask="Which distribution?", correct=DIST[4], solve=sol_trade_log,
                     hint="Read the bold sentence carefully. Does the chance change after each pick?")]),
    dict(title="The \"overdue\" signal", setting="Algorithmic trading",
         story="A trading algorithm fires a buy signal on any given day with probability 0.25, independently. "
               "It has not fired for 10 days, and a colleague says a signal is overdue. "
               "What is the probability that the next signal arrives within the next 2 days?",
         parts=[dict(ask="Which distribution?", correct=DIST[6], solve=sol_memoryless,
                     hint="We are waiting for a first success. Do the 10 quiet days matter?")]),
    dict(title="Windshield dots", setting="Auto-parts manufacturer",
         story="Air bubbles occasionally leave \"dots\" in windshield glass, on average 0.8 dots per windshield. "
               "A windshield is accepted if it has fewer than 3 dots. What proportion is accepted?",
         parts=[dict(ask="Which distribution?", correct=DIST[8], solve=sol_windshield,
                     hint="Is there a list of trials, or are you counting occurrences in a stretch of space?")]),
    dict(title="Delinquent credit cards", setting="Credit-card issuer",
         story="Of 10,000 credit-card accounts, 300 are delinquent. A risk analyst samples 50 **different** accounts. "
               "Find the probability that exactly 2 of them are delinquent.",
         parts=[dict(ask="Which distribution (and is there a shortcut)?", correct=DIST[3], solve=sol_accounts,
                     hint="Without replacement, yes. But what percentage of the population is being sampled?")]),
    dict(title="Payment errors", setting="Payment processor",
         story="A processor handles 2,000 payments a day; each payment independently has a 0.001 chance of an error. "
               "Find the probability of at most 3 errors in a day.",
         parts=[dict(ask="Which distribution (and is there a shortcut)?", correct=DIST[5], solve=sol_payments,
                     hint="Fixed number of trials and the same p, so what is the exact model? Then look at how big n and how small p are.")]),
    dict(title="IPO roadshow: one story, three questions", setting="Investment bank",
         story="During an IPO roadshow, 30% of the institutional investors who hear the pitch place an order, independently. "
               "On launch day, orders reach the order book at an average rate of 3 per hour.",
         parts=[dict(ask="(a) The team pitches to 10 investors. X = number who place an order. Find P(X ≥ 4).",
                     correct=DIST[4], solve=sol_ipo_a, hint="Is the number of pitches fixed?"),
                dict(ask="(b) The team pitches until the first investor orders. X = pitches needed. Find P(X ≤ 3).",
                     correct=DIST[6], solve=sol_ipo_b, hint="When does the team stop?"),
                dict(ask="(c) X = number of orders reaching the book in one hour on launch day. Find P(X = 0).",
                     correct=DIST[8], solve=sol_ipo_c, hint="Is there a list of trials, or a rate per hour?")]),
]

# ==========================================
# APP HEADER & DATA OVERVIEW (THE QUESTION BANK)
# ==========================================
st.title("🧩 Chapter 4 Practice: Which Distribution Is It?")

st.success("""
**🎯 Core Objective:** In an exam nobody tells you which distribution to use. The real skill is **recognising** it from the story.
Every question below asks your group to **choose the distribution first**, then reveal a fully worked answer with a chart.
""")

with st.expander("🔍 Step 1: Inspect the Question Bank (settings only, no answers)", expanded=False):
    bank = pd.DataFrame({
        "Q": range(1, len(QUESTIONS) + 1),
        "Title": [q["title"] for q in QUESTIONS],
        "Business setting": [q["setting"] for q in QUESTIONS],
        "Parts": [len(q["parts"]) for q in QUESTIONS],
    })
    st.dataframe(bank, width='stretch', hide_index=True)

with st.expander("👥 How to work through each question in your group", expanded=True):
    st.markdown("""
    1. **Read alone (1 minute).** Underline what is being counted and how items are selected.
    2. **Discuss (3 minutes).** Use the four key questions: *Is the number of trials fixed? With or without replacement? Waiting for a first success? Counting events in an interval?*
    3. **Vote.** Choose your group's answer below. Open the hint only if you are stuck.
    4. **Reveal.** Switch on the reveal toggle and compare your reasoning with the worked solution.
    """)

reveal_all = st.sidebar.toggle("Instructor: reveal all answers", value=False, key="pr_reveal_all")

# ==========================================
# QUESTION NAVIGATION
# ==========================================
n_q = len(QUESTIONS)
st.session_state.setdefault("q_nav", 1)


def go_step(step):
    st.session_state["q_nav"] = min(max(st.session_state["q_nav"] + step, 1), n_q)


nav1, nav2, nav3 = st.columns([1, 8, 1])
nav1.button("⬅ Previous", on_click=go_step, args=(-1,), key="nav_prev")
nav3.button("Next ➡", on_click=go_step, args=(1,), key="nav_next")
with nav2:
    st.radio("Go to question:", list(range(1, n_q + 1)), horizontal=True, key="q_nav")

idx = st.session_state["q_nav"] - 1
q = QUESTIONS[idx]

st.markdown("---")
st.header(f"Question {idx + 1}: {q['title']}")
st.caption(f"Setting: {q['setting']}")
st.markdown(q["story"])

for j, part in enumerate(q["parts"]):
    options = part.get("options", DIST)
    with st.container(border=True):
        st.markdown(f"#### {part['ask']}")
        pick = st.radio("Your group's answer:", options, index=None, key=f"pick_{idx}_{j}")
        with st.expander("💡 Hint"):
            st.markdown(part["hint"])
        show = st.toggle("👥 We have discussed it: reveal the answer", key=f"rev_{idx}_{j}") or reveal_all
        if show:
            correct = part["correct"]
            same_family = options is DIST and pick is not None and pick.split(",")[0] == correct.split(",")[0]
            if pick == correct:
                st.success(f"**Correct!** {correct}")
            elif pick is None:
                st.info(f"**Answer:** {correct}")
            elif same_family:
                st.warning(f"**Close.** You chose *{pick}*. The full answer is **{correct}**: think about whether a shortcut applies.")
            else:
                st.error(f"**Not quite.** You chose *{pick}*. The answer is **{correct}**.")
            part["solve"](f"sol_{idx}_{j}")

# ==========================================
# GROUP SCOREBOARD
# ==========================================
st.markdown("---")
answered = right = 0
for i, qq in enumerate(QUESTIONS):
    for j, part in enumerate(qq["parts"]):
        choice = st.session_state.get(f"pick_{i}_{j}")
        if choice is not None:
            answered += 1
            right += int(choice == part["correct"])
total_parts = sum(len(qq["parts"]) for qq in QUESTIONS)
s1, s2, s3 = st.columns(3)
s1.metric("Parts answered by your group", f"{answered} / {total_parts}")
s2.metric("Correct choices", f"{right}")
s3.metric("Accuracy so far", f"{right / answered:.0%}" if answered else "–")
st.caption("The scoreboard only counts choices made in this browser session. Refreshing the page starts again.")
