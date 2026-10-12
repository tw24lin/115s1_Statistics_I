import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="Week 6: Probability Intuition", page_icon="🎲", layout="wide")

# ==========================================
# CSS INJECTION (Targeting Tab Headers)
# ==========================================
st.markdown("""
<style>
    div[data-testid="stTabs"] button[role="tab"] {
        padding: 1.25rem 2.5rem !important;
    }
    div[data-testid="stTabs"] button[role="tab"] p {
        font-size: 1.2rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stTabs"] button[role="tab"]:hover {
        background-color: #f0f2f6 !important;
        border-radius: 5px 5px 0px 0px !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# DYNAMIC DATA SIMULATION
# ==========================================
@st.cache_data
def generate_financial_data(n_days=1000, tech_bias=0.55):
    """Generates synthetic financial data to teach probability concepts."""
    rng = np.random.default_rng(42)
    
    # Simulate Market Regime (Bull, Bear, Flat) - A Chance Experiment
    regimes = rng.choice(['Bull', 'Bear', 'Flat'], size=n_days, p=[0.4, 0.3, 0.3])
    
    # Simulate Tech Stock Direction based on Regime and Bias
    tech_up = np.zeros(n_days, dtype=bool)
    for i in range(n_days):
        prob = tech_bias if regimes[i] == 'Bull' else (tech_bias - 0.2 if regimes[i] == 'Bear' else tech_bias - 0.1)
        tech_up[i] = rng.random() < prob
        
    # Simulate Bank Stock Direction (Slightly correlated with Tech)
    bank_up = np.zeros(n_days, dtype=bool)
    for i in range(n_days):
        prob = 0.6 if tech_up[i] else 0.4
        bank_up[i] = rng.random() < prob
        
    # Simulate Default Event (Rare event, depends on Bear market)
    default_event = np.zeros(n_days, dtype=bool)
    for i in range(n_days):
        prob = 0.05 if regimes[i] == 'Bear' else 0.01
        default_event[i] = rng.random() < prob
        
    df = pd.DataFrame({
        'Day': range(1, n_days + 1),
        'Market_Regime': regimes,
        'Tech_Up': tech_up,
        'Bank_Up': bank_up,
        'Default_Occurred': default_event
    })
    return df

# Initialize session state for LLN demo
if 'lln_n' not in st.session_state:
    st.session_state['lln_n'] = 10

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("🎲 Intuition Engine: Probability Fundamentals")

st.success("""
**🎯 Core Objective:** Probability is the mathematical language of uncertainty. In finance, it helps us quantify risk, forecast returns, and price assets. Use the interactive sandboxes below to build an intuitive understanding of sample spaces, events, and the rules of probability.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (The 'Universe' of Outcomes)", expanded=False):
    st.markdown("We have simulated **1,000 trading days**. Every row represents a single **Trial** (or execution of an experiment).")
    df = generate_financial_data()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df.head(10), width='stretch')
    with col2:
        st.markdown(f"""
        **Total Trials ($N$):** {len(df)} days
        
        **Variables (Outcomes):**
        * **Market_Regime:** Categorical (Bull, Bear, Flat)
        * **Tech_Up:** Boolean (Did the Tech sector go up?)
        * **Bank_Up:** Boolean (Did the Bank sector go up?)
        * **Default_Occurred:** Boolean (Did a credit default occur?)
        """)

# Create Tabs mapping to the Concept Checklist
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Foundations", 
    "2. LLN & Types of Prob", 
    "3. Compound Events (AND, OR, NOT)", 
    "4. Conditional Prob & Odds",
    "5. Interactive Terminology"
])

# ==========================================
# TAB 1: FOUNDATIONS (Concepts 1, 2, 3, 4, 5, 6)
# ==========================================
with tab1:
    st.header("1. The Foundations of Probability")
    
    col1, col2 = st.columns([1.5, 2])
    with col1:
        st.info("💡##### **Concept:** An **Experiment** is an action with uncertain results. An **Outcome** is a single result. The **Sample Space ($S$)** is the set of *all possible* outcomes. An **Event** is a specific collection of outcomes.")
        
        st.markdown("### The 'Experiment'")
        st.markdown("Let's say our experiment is **observing the Market Regime** on a random day.")
        
        st.markdown("#### The Sample Space ($S$)")
        st.latex(r"S = \{ \text{Bull}, \text{Bear}, \text{Flat} \}")
        
        st.markdown("#### An Event ($A$)")
        st.markdown("Let Event $A$ = The market is NOT Flat.")
        st.latex(r"A = \{ \text{Bull}, \text{Bear} \}")

        st.markdown("---")
        st.markdown("### Calculating Probability")
        st.markdown("If outcomes are **Equally Likely** (like a fair die), probability is simple:")
        st.latex(r"P(A) = \frac{\text{Number of Outcomes in A}}{\text{Total Outcomes in S}}")
        st.markdown("However, in reality (and in our simulated data), a market is usually **Biased** (not equally likely).")
        
    with col2:
        st.markdown("### Observe the Actual Probabilities")
        st.markdown("Use the selector to see how frequently different events occurred in our 1,000-day dataset. Notice how these empirical probabilities are between 0 and 1.")
        
        event_choice = st.selectbox("Select an Event to analyze:", [
            "Event A: The Market Regime is 'Bull'",
            "Event B: The Tech Sector went Up",
            "Event C: A Credit Default Occurred"
        ])
        
        if "Regime" in event_choice:
            counts = df['Market_Regime'].value_counts(normalize=True).reset_index()
            counts.columns = ['Outcome', 'Probability']
            fig = px.bar(counts, x='Outcome', y='Probability', title="Probability of Market Regimes (Sample Space)", text_auto='.2f', color='Outcome')
            event_prob = counts[counts['Outcome'] == 'Bull']['Probability'].values[0]
            event_name = "Market = Bull"
        elif "Tech" in event_choice:
            counts = df['Tech_Up'].value_counts(normalize=True).reset_index()
            counts['Outcome'] = counts['Tech_Up'].map({True: 'Up', False: 'Down'})
            counts.columns = ['Tech_Up', 'Probability', 'Outcome']
            fig = px.bar(counts, x='Outcome', y='Probability', title="Probability of Tech Sector Direction", text_auto='.2f', color='Outcome')
            event_prob = counts[counts['Outcome'] == 'Up']['Probability'].values[0]
            event_name = "Tech = Up"
        else:
            counts = df['Default_Occurred'].value_counts(normalize=True).reset_index()
            counts['Outcome'] = counts['Default_Occurred'].map({True: 'Default', False: 'No Default'})
            counts.columns = ['Default_Occurred', 'Probability', 'Outcome']
            fig = px.bar(counts, x='Outcome', y='Probability', title="Probability of a Credit Default", text_auto='.4f', color='Outcome')
            event_prob = counts[counts['Outcome'] == 'Default']['Probability'].values[0]
            event_name = "Default = True"
            
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        
        # String concatenation replaces complex f-string LaTeX formatting
        st.markdown("**Calculated Probability:** $P(\\text{" + event_name + "}) = " + f"{event_prob:.4f}$")

# ==========================================
# TAB 2: LAW OF LARGE NUMBERS (Concept 7)
# ==========================================
with tab2:
    st.header("2. The Law of Large Numbers (LLN)")
    
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.info("💡##### **Concept:** The **Theoretical Probability** is what we expect mathematically. The **Empirical (Observed) Probability** is what actually happens in real life. The **Law of Large Numbers** states that as the number of repetitions (trials) increases, the empirical probability gets closer and closer to the theoretical probability.")
        
        st.markdown("### The Coin Toss Illusion")
        st.markdown("Let's simulate tossing a **Fair Coin** (Probability of Heads = 0.5).")
        
        n_trials = st.slider("Number of Tosses ($n$):", min_value=1, max_value=2000, value=st.session_state['lln_n'], step=10)
        st.session_state['lln_n'] = n_trials
        
        # Simulate flips
        rng_lln = np.random.default_rng(777) # Fixed seed for stable path visualization
        flips = rng_lln.choice([0, 1], size=n_trials) # 1 is Heads, 0 is Tails
        running_avg = np.cumsum(flips) / np.arange(1, n_trials + 1)
        
        final_prob = running_avg[-1]
        
        st.markdown(f"""
        * **Theoretical $P(Heads)$:** `0.5000`
        * **Empirical $P(Heads)$ after {n_trials} tosses:** `{final_prob:.4f}`
        """)
        
        if n_trials < 50:
            st.warning("##### **Notice how wild the empirical probability is! With a small $n$, luck plays a massive role.**")
        elif n_trials > 1000:
            st.success("##### **Notice how the line flattens out right at 0.5. This is the Law of Large Numbers in action.**")

    with col2:
        lln_df = pd.DataFrame({'Toss': range(1, n_trials + 1), 'Running_Prob': running_avg})
        fig_lln = go.Figure()
        fig_lln.add_trace(go.Scatter(x=lln_df['Toss'], y=lln_df['Running_Prob'], mode='lines', name='Empirical Prob', line=dict(color='blue')))
        fig_lln.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Theoretical Prob (0.5)")
        
        fig_lln.update_layout(
            title="Running Average of Heads over $n$ Tosses",
            xaxis_title="Number of Tosses ($n$)",
            yaxis_title="Empirical Probability of Heads",
            yaxis_range=[0, 1]
        )
        st.plotly_chart(fig_lln, use_container_width=True)

# ==========================================
# TAB 3: COMPOUND EVENTS (Concepts 8, 9, 10)
# ==========================================
with tab3:
    st.header("3. Compound Events (AND, OR, NOT)")
    
    st.info("💡##### **Concept:** We can combine basic events to ask more complex questions. \n\n*   **AND ($\cap$):** Both events must happen at the same time.\n*   **OR ($\cup$):** Either Event A happens, Event B happens, or BOTH happen.\n*   **Complement ($'$):** Everything that is NOT in the event.")
    
    c1, c2, c3 = st.columns(3)
    
    # Define our two events from the data
    event_A = df['Market_Regime'] == 'Bull' # A = Bull Market
    event_B = df['Tech_Up'] == True         # B = Tech Up
    
    p_A = event_A.mean()
    p_B = event_B.mean()
    
    with c1:
        st.markdown("### The \"AND\" Event ($\cap$)")
        st.markdown("Let's look for days where the market is Bull **AND** Tech goes Up.")
        
        # Calculate AND
        event_A_and_B = event_A & event_B
        p_A_and_B = event_A_and_B.mean()
        
        st.latex(r"P(A \cap B)")
        st.markdown(f"**Result:** Out of 1000 days, this happened {event_A_and_B.sum()} times.")
        st.markdown(f"**$P(A \cap B) = {p_A_and_B:.3f}$**")
        st.caption("Notice this probability is smaller than both $P(A)$ and $P(B)$. It's harder for *two* things to happen simultaneously.")

    with c2:
        st.markdown("### The \"OR\" Event ($\cup$)")
        st.markdown("Let's look for days where the market is Bull **OR** Tech goes Up.")
        
        # Calculate OR
        event_A_or_B = event_A | event_B
        p_A_or_B = event_A_or_B.mean()
        
        st.latex(r"P(A \cup B)")
        st.markdown(f"**Result:** Out of 1000 days, this happened {event_A_or_B.sum()} times.")
        st.markdown(f"**$P(A \cup B) = {p_A_or_B:.3f}$**")
        st.caption("Notice this probability is large. It includes days that are just Bull, days that are just Tech Up, and days that are both.")

    with c3:
        st.markdown("### The Complement ($'$ or $^c$)")
        st.markdown("Let's look for days where the market is **NOT** Bull.")
        
        # Calculate Complement
        event_not_A = ~event_A
        p_not_A = event_not_A.mean()
        
        st.latex(r"P(A') = 1 - P(A)")
        st.latex(r"P(A^{c}) = 1 - P(A)")
        st.markdown(f"**Result:** Out of 1000 days, this happened {event_not_A.sum()} times.")
        st.markdown(f"**$P(A') = {p_not_A:.3f}$**")
        st.caption(f"Check the math: $P(A) + P(A') = {p_A:.3f} + {p_not_A:.3f} = 1.0$.")

# ==========================================
# TAB 4: CONDITIONAL PROBABILITY & ODDS (Concepts 11, 12)
# ==========================================
with tab4:
    st.header("4. Conditional Probability & Odds")
    
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.info("💡##### **Concept:** **Conditional Probability** ($P(A {\\vert} B)$) is the probability of A occurring *given that* B has already occurred. We shrink our 'universe' (sample space) from all possibilities down to only the situations where B is true.")
        
        st.markdown("### The Scenario")
        st.markdown("Let Event $A$ = A **Default Occurs**.")
        st.markdown("Let Event $B$ = We are in a **Bear Market**.")
        
        # Base probabilities
        p_default = df['Default_Occurred'].mean()
        p_bear = (df['Market_Regime'] == 'Bear').mean()
        p_default_and_bear = (df['Default_Occurred'] & (df['Market_Regime'] == 'Bear')).mean()
        
        st.markdown("If we don't know what market we are in, the baseline probability of a default is quite low:")
        st.latex(f"P(A) = {p_default:.3f}")
        
        st.markdown("---")
        st.markdown("### The Condition ($A {\\vert} B$)")
        st.markdown("Now, assume someone tells you **we are definitely in a Bear Market**. How does that change the risk of default?")
        
        # Formula Calculation
        p_default_given_bear = p_default_and_bear / p_bear
        
        # String concatenation replaces complex f-string LaTeX formatting
        st.latex(r"P(A|B) = \frac{P(A \cap B)}{P(B)}")
        st.latex(r"P(A|B) = \frac{" + f"{p_default_and_bear:.3f}" + r"}{" + f"{p_bear:.3f}" + r"} = \mathbf{" + f"{p_default_given_bear:.3f}" + r"}")
        
        if p_default_given_bear > p_default:
            st.warning(f"##### **Insight:** Knowing we are in a Bear Market significantly increases our estimate of default risk (from {p_default:.3f} to {p_default_given_bear:.3f})! The events are dependent.")
            
    with col2:
        st.markdown("### Odds")
        st.info("💡##### **Concept:** **Odds** present probability as a ratio of success to failure. It compares the chance of something happening directly against the chance of it *not* happening.")
        
        st.markdown("Let's calculate the Odds of being in a Bull Market.")
        
        p_bull = (df['Market_Regime'] == 'Bull').mean()
        p_not_bull = 1 - p_bull
        
        odds_bull = p_bull / p_not_bull
        
        # String concatenation replaces complex f-string LaTeX formatting
        st.latex(r"\text{Odds} = \frac{P(A)}{1 - P(A)}")
        st.latex(r"\text{Odds} = \frac{" + f"{p_bull:.3f}" + r"}{" + f"{p_not_bull:.3f}" + r"} = " + f"{odds_bull:.2f}")
        
        st.markdown(f"**Interpretation:** For every 1 day the market is NOT Bull, there are {odds_bull:.2f} days where it IS Bull.")
        st.caption("Note: While odds are useful for payouts in gambling, statisticians usually prefer raw probabilities.")

# ==========================================
# TAB 5: INTERACTIVE TERMINOLOGY EXPLORER (Concept 13)
# ==========================================
with tab5:
    st.header("5. Interactive Terminology Explorer")
    st.markdown("Instead of just reading a list of definitions, let's actively build them using our 1000-day financial dataset.")
    
    col_def1, col_def2 = st.columns(2)
    
    with col_def1:
        st.subheader("1. Experiment & Outcome")
        st.markdown("**Experiment:** The act of observing one random trading day from our dataset.\n\n**Outcome:** The specific, single result of that observation.")
        
        if st.button("🎲 Run Experiment (Draw 1 Random Day)"):
            random_day = df.sample(1).iloc[0]
            st.success(f"**The Outcome:** \n* Day: {random_day['Day']} \n* Market Regime: **{random_day['Market_Regime']}** \n* Tech Sector Up: **{random_day['Tech_Up']}** \n* Default Occurred: **{random_day['Default_Occurred']}**")

    with col_def2:
        st.subheader("2. Sample Space ($S$)")
        st.markdown("The set of *all possible* unique outcomes we could theoretically observe in our experiment.")
        # Calculate unique combos of the features
        unique_outcomes = df[['Market_Regime', 'Tech_Up', 'Default_Occurred']].drop_duplicates().reset_index(drop=True)
        with st.expander("Click to view the full Sample Space (All theoretical combinations)"):
            st.dataframe(unique_outcomes, use_container_width=True)

    st.markdown("---")
    st.subheader("3. Build Your Own Events")
    st.markdown("An **Event** is simply a collection of outcomes. Use the dropdowns below to define Event A and Event B, and watch how the compound terminology updates mathematically in real-time.")
    
    c_evt1, c_evt2 = st.columns(2)
    with c_evt1:
        event_a_str = st.selectbox("Define Event A:", [
            "Market is Bull", 
            "Market is Bear", 
            "Market is Flat", 
            "Tech Sector went Up", 
            "Credit Default Occurred"
        ], index=0)
    with c_evt2:
        event_b_str = st.selectbox("Define Event B:", [
            "Tech Sector went Up", 
            "Credit Default Occurred", 
            "Market is Bull", 
            "Market is Bear",
            "Market is Flat"
        ], index=0)

    # Map string selections to boolean masks on our dataset
    def create_mask(choice):
        if choice == "Market is Bull": return df['Market_Regime'] == 'Bull'
        if choice == "Market is Bear": return df['Market_Regime'] == 'Bear'
        if choice == "Market is Flat": return df['Market_Regime'] == 'Flat'
        if choice == "Tech Sector went Up": return df['Tech_Up'] == True
        if choice == "Credit Default Occurred": return df['Default_Occurred'] == True

    mask_a = create_mask(event_a_str)
    mask_b = create_mask(event_b_str)

    # Calculate probabilities
    prob_a = mask_a.mean()
    prob_b = mask_b.mean()
    prob_not_a = (~mask_a).mean()
    prob_a_and_b = (mask_a & mask_b).mean()
    prob_a_or_b = (mask_a | mask_b).mean()
    prob_a_given_b = prob_a_and_b / prob_b if prob_b > 0 else 0
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    res1, res2, res3 = st.columns(3)
    
    with res1:
        st.markdown("#### The Primary Event")
        st.info(f"**Probability ($P(A)$)**\n\n$P(A)$ = {prob_a:.3f}\n\n*The chance of Event A happening.*")
        st.error(f"**Complement ($A'$)**\n\n$P(A')$ = {prob_not_a:.3f}\n\n*The chance of Event A NOT happening ($1 - P(A)$).*")

    with res2:
        st.markdown("#### Compound Events")
        st.success(f"**Intersection ($A \cap B$)**\n\n$P(A \\text{{ AND }} B)$ = {prob_a_and_b:.3f}\n\n*The chance both A and B happen on the same day.*")
        st.warning(f"**Union ($A \cup B$)**\n\n$P(A \\text{{ OR }} B)$ = {prob_a_or_b:.3f}\n\n*The chance that A happens, B happens, or both.*")

    with res3:
        st.markdown("#### Conditional Probability")
        st.metric(label="Given ( A | B )", value=f"{prob_a_given_b:.3f}")
        st.markdown(f"*If we **already know** that {event_b_str} (Event B), this is the updated probability that {event_a_str} (Event A).*")