import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIGURATION (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="Week 7: Probability Rules & Trees", page_icon="🌳", layout="wide")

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
# DYNAMIC DATA SIMULATION (EXACT PROPORTIONS)
# ==========================================
@st.cache_data
def generate_loan_data():
    """
    Generates synthetic corporate loan data using exact mathematical proportions 
    so that empirical probabilities perfectly match theoretical independence.
    """
    rng = np.random.default_rng(42)
    data = []
    
    # To demonstrate perfect mathematical independence, we force the distribution:
    # 1000 Total Loans. 500 North, 500 South. 
    # High Rating (>= 600): 600 total (300 North, 300 South). 10% Default Rate.
    # Low Rating (< 600): 400 total (200 North, 200 South). 40% Default Rate.
    
    # 1. High Rating, North Region (300 loans)
    for _ in range(30): data.append({'Region': 'North', 'Rating': 'High', 'Defaulted': True, 'Credit_Score': rng.uniform(600, 850)})
    for _ in range(270): data.append({'Region': 'North', 'Rating': 'High', 'Defaulted': False, 'Credit_Score': rng.uniform(600, 850)})
    
    # 2. High Rating, South Region (300 loans)
    for _ in range(30): data.append({'Region': 'South', 'Rating': 'High', 'Defaulted': True, 'Credit_Score': rng.uniform(600, 850)})
    for _ in range(270): data.append({'Region': 'South', 'Rating': 'High', 'Defaulted': False, 'Credit_Score': rng.uniform(600, 850)})
    
    # 3. Low Rating, North Region (200 loans)
    for _ in range(80): data.append({'Region': 'North', 'Rating': 'Low', 'Defaulted': True, 'Credit_Score': rng.uniform(300, 599.9)})
    for _ in range(120): data.append({'Region': 'North', 'Rating': 'Low', 'Defaulted': False, 'Credit_Score': rng.uniform(300, 599.9)})
    
    # 4. Low Rating, South Region (200 loans)
    for _ in range(80): data.append({'Region': 'South', 'Rating': 'Low', 'Defaulted': True, 'Credit_Score': rng.uniform(300, 599.9)})
    for _ in range(120): data.append({'Region': 'South', 'Rating': 'Low', 'Defaulted': False, 'Credit_Score': rng.uniform(300, 599.9)})
    
    df = pd.DataFrame(data)
    df['Loan_ID'] = range(1, 1001)
    df['Loan_Amount'] = rng.normal(50000, 15000, 1000).clip(10000, 100000)
    
    # Shuffle the dataset so it looks realistic
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

df = generate_loan_data()
N_TOTAL = len(df)

# ==========================================
# APP HEADER & DATA OVERVIEW
# ==========================================
st.title("🌳 Intuition Engine: Probability Interactions")

st.success("""
**🎯 Core Objective:** Instead of memorizing formulas, we will actively manipulate a perfectly distributed 1,000-loan portfolio. You will physically separate data to create mutually exclusive sets, filter populations to prove strict mathematical independence, and construct interactive probability trees to master conditional logic.
""")

with st.expander("🔍 Step 1: Inspect the Raw Data (The 'Universe' of Outcomes)", expanded=False):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df[['Loan_ID', 'Credit_Score', 'Loan_Amount', 'Region', 'Rating', 'Defaulted']].head(6), width='stretch')
    with col2:
        st.markdown(f"""
        **Total Loans ($N$):** {N_TOTAL}
        
        **Variables:**
        * **Credit_Score:** 300 to 850
        * **Rating:** High ($\ge 600$), Low ($< 600$)
        * **Region:** North, South
        * **Defaulted:** True, False
        """)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Mutually Exclusive & Addition", 
    "2. Independence & Multiplication", 
    "3. Contingency Heatmaps", 
    "4. Dynamic Trees", 
    "5. Venn Visualizer & Limitations"
])

# ==========================================
# TAB 1: MUTUALLY EXCLUSIVE & THE ADDITION RULE
# ==========================================
with tab1:
    st.header("1. Mutually Exclusive Events & The Addition Rule")
    st.info("💡 **Intuition:** Events are mutually exclusive if they cannot happen at the same time. Let's test this by physically moving the boundaries of two events. If the two zones don't overlap, they are mutually exclusive, and their intersection is zero.")
    
    col_me1, col_me2 = st.columns([1, 1.5])
    
    with col_me1:
        st.markdown("### Define Your Events")
        st.markdown("**Event A:** Loans with Credit Score **Below 600**.")
        mask_a = df['Credit_Score'] < 600
        
        st.markdown("**Event B:** Loans with Credit Score **Above $X$**.")
        threshold_b = st.slider("Set threshold $X$ for Event B:", min_value=500, max_value=700, value=650, step=10)
        mask_b = df['Credit_Score'] > threshold_b
        
        overlap = (mask_a & mask_b).sum()
        
        st.markdown("### The Addition Rule")
        st.markdown("The **General Addition Rule** states:")
        st.latex(r"P(A \cup B) = P(A) + P(B) - P(A \cap B)")
        
        if overlap == 0:
            st.error(f"**Verdict: MUTUALLY EXCLUSIVE.** The boundaries do not touch. Zero loans fit both criteria.")
            st.latex(r"P(A \cap B) = 0")
            st.markdown("Because they are mutually exclusive, the rule mathematically simplifies to:")
            st.latex(r"P(A \cup B) = P(A) + P(B)")
        else:
            st.success(f"**Verdict: NOT Mutually Exclusive.** The boundaries overlap! {overlap} loans fit both criteria.")
            st.latex(r"P(A \cap B) > 0")
            st.markdown("We must subtract the overlap to avoid double-counting:")
            st.latex(r"P(A \cup B) = P(A) + P(B) - \text{Overlap}")

    with col_me2:
        df['ME_Status'] = 'Neither'
        df.loc[mask_a, 'ME_Status'] = 'Only Event A (< 600)'
        df.loc[mask_b, 'ME_Status'] = f'Only Event B (> {threshold_b})'
        df.loc[mask_a & mask_b, 'ME_Status'] = 'Overlap (Both)'
        
        color_map = {
            'Neither': '#e0e0e0',
            'Only Event A (< 600)': '#1f77b4',
            f'Only Event B (> {threshold_b})': '#ff7f0e',
            'Overlap (Both)': '#d62728'
        }
        
        fig_me = px.scatter(df, x='Credit_Score', y='Loan_Amount', color='ME_Status',
                            color_discrete_map=color_map, opacity=0.8,
                            title="Visualizing the Sample Space and Intersection")
        fig_me.add_vline(x=600, line_dash="dash", line_color="blue", annotation_text="Event A Limit")
        fig_me.add_vline(x=threshold_b, line_dash="dash", line_color="orange", annotation_text="Event B Limit")
        fig_me.update_layout(height=400, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_me, width='stretch')

# ==========================================
# TAB 2: INDEPENDENCE & THE MULTIPLICATION RULE
# ==========================================
with tab2:
    st.header("2. Independent Events & The Multiplication Rule")
    st.info("💡 **Intuition:** Two events are independent if learning that one occurred gives you *zero new information* about the probability of the other occurring. We visualize this using the 'Water Level' test.")
    
    col_ind1, col_ind2 = st.columns([1.2, 1])
    
    with col_ind1:
        st.markdown("### The Multiplication Rule")
        st.markdown("The **General Multiplication Rule** applies to all events:")
        st.latex(r"P(A \cap B) = P(A|B) \times P(B)")
        
        st.markdown("If two events are mathematically **Independent**, knowing $B$ provides no new information about $A$. Therefore, $P(A|B) = P(A)$. When events are independent, the rule simplifies to:")
        st.latex(r"P(A \cap B) = P(A) \times P(B)")
        
        st.markdown("---")
        st.markdown("### The 'Water Level' Test")
        st.markdown("Let our target event ($A$) be **Default**. We want to know if Default risk is dependent on another factor ($B$).")
        
        condition = st.radio("Select a condition (Event B) to apply:", [
            "Given the loan is from the North Region",
            "Given the loan has a Low Rating (<600)"
        ])
        
        base_default_rate = df['Defaulted'].mean()
        
        if "North" in condition:
            subset = df[df['Region'] == 'North']
            cond_label = "Region = North"
        else:
            subset = df[df['Rating'] == 'Low']
            cond_label = "Rating = Low"
            
        subset_default_rate = subset['Defaulted'].mean()
        
        st.markdown(f"**Baseline Risk:** $P(\\text{{Default}}) = {base_default_rate:.3f}$")
        st.markdown(f"**Conditional Risk:** $P(\\text{{Default}} | \\text{{{cond_label}}}) = {subset_default_rate:.3f}$")
        
        if base_default_rate == subset_default_rate:
            st.success(f"**Verdict: EXACTLY INDEPENDENT.** The 'water level' of risk is perfectly flat ($0.220 = 0.220$). Knowing the Region provided absolutely no new predictive power. Therefore, $P(A|B) = P(A)$, and we can use the simplified multiplication rule.")
        else:
            st.warning(f"**Verdict: DEPENDENT.** The 'water level' jumped dramatically! Knowing the Rating completely changes our expectation of Default risk ($0.220 \\neq 0.400$). Therefore, $P(A|B) \\neq P(A)$, and we MUST use the General Multiplication Rule.")

    with col_ind2:
        pop_counts = df['Defaulted'].value_counts(normalize=True).sort_index()
        sub_counts = subset['Defaulted'].value_counts(normalize=True).sort_index()
        
        fig_ind = go.Figure()
        fig_ind.add_trace(go.Bar(x=['Entire Population'], y=[pop_counts.get(True, 0)], name='Default', marker_color='#d62728'))
        fig_ind.add_trace(go.Bar(x=['Entire Population'], y=[pop_counts.get(False, 0)], name='No Default', marker_color='#1f77b4'))
        
        fig_ind.add_trace(go.Bar(x=[f'Subset:<br>{cond_label}'], y=[sub_counts.get(True, 0)], name='Default', marker_color='#d62728', showlegend=False))
        fig_ind.add_trace(go.Bar(x=[f'Subset:<br>{cond_label}'], y=[sub_counts.get(False, 0)], name='No Default', marker_color='#1f77b4', showlegend=False))
        
        fig_ind.update_layout(barmode='stack', title="Proportion of Defaults (The Water Level Test)", yaxis_title="Probability", height=450)
        fig_ind.add_hline(y=base_default_rate, line_dash="dash", line_color="black", annotation_text="Baseline 'Water Level'")
        
        st.plotly_chart(fig_ind, width='stretch')

# # ==========================================
# # TAB 3: CONTINGENCY HEATMAPS
# # ==========================================
# with tab3:
#     st.header("3. Contingency Tables & Conditional Extraction")
#     st.info("💡 **Intuition:** A contingency table is a grid organizing two variables. The true power comes from transforming the raw counts into row percentages, which instantly reveals conditional probabilities ($P(\text{Column} | \text{Row})$).")
    
#     col_ct1, col_ct2 = st.columns([1, 1])
    
#     with col_ct1:
#         view_type = st.radio("Select Table View:", [
#             "Raw Counts (Sample Sizes)",
#             "Row Percentages (Conditional Probabilities)"
#         ])
        
#         if "Counts" in view_type:
#             ctab = pd.crosstab(df['Rating'], df['Defaulted'], margins=True, margins_name="Total")
#             st.markdown("### Raw Counts Matrix")
#             st.dataframe(ctab.style.background_gradient(cmap='Blues', axis=None), width='stretch')
#             st.caption("Shows the exact number of loans falling into each intersection.")
#         else:
#             ctab_pct = pd.crosstab(df['Rating'], df['Defaulted'], normalize='index') * 100
#             st.markdown("### Conditional Probability Matrix ($P(\text{Column} | \text{Row})$)")
#             st.dataframe(ctab_pct.style.background_gradient(cmap='Reds', axis=1).format("{:.1f}%"), width='stretch')
#             st.caption("Row percentages force each row to sum to 100%. This perfectly represents $P(\text{Default} | \text{Rating})$.")

#     with col_ct2:
#         st.markdown("### Extracting the Math")
#         if "Counts" in view_type:
#             st.markdown("To find $P(\\text{Default} | \\text{Low Rating})$ using raw counts, we restrict our universe to just the 'Low' row.")
#             st.latex(r"P(\text{Def} | \text{Low}) = \frac{\text{Intersect count (Low \& Def)}}{\text{Total count in Low row}}")
#             num = ctab.loc['Low', True]
#             den = ctab.loc['Low', 'Total']
#             st.latex(r"= \frac{" + f"{num}" + r"}{" + f"{den}" + r"} = \mathbf{" + f"{(num/den):.3f}" + r"}")
#         else:
#             st.markdown("When viewing Row Percentages, the conditional probability is calculated for you instantly!")
#             val = ctab_pct.loc['Low', True]
#             st.latex(r"P(\text{Default} | \text{Low Rating}) = \mathbf{" + f"{val/100:.3f}" + r"}")
#             st.success("Notice how the heatmap instantly highlights that Low Rating loans are much more likely to default. This visual imbalance proves dependence.")


# ==========================================
# TAB 3: CONTINGENCY HEATMAPS
# ==========================================
with tab3:
    st.header("3. Contingency Tables & Conditional Extraction")
    st.info(r"💡 **Intuition:** A contingency table is a grid organizing two variables[cite: 52]. The true power comes from transforming the raw counts into row percentages, which instantly reveals conditional probabilities ($P(\text{Column} | \text{Row})$)[cite: 52].")
    
    col_ct1, col_ct2 = st.columns([1, 1])
    
    with col_ct1:
        view_type = st.radio("Select Table View:", [
            "Raw Counts (Sample Sizes)",
            "Row Percentages (Conditional Probabilities)"
        ])
        
        if "Counts" in view_type:
            ctab = pd.crosstab(df['Rating'], df['Defaulted'], margins=True, margins_name="Total")
            st.markdown("### Raw Counts Matrix")
            st.dataframe(ctab.style.background_gradient(cmap='Blues', axis=None), use_container_width=True)
            st.caption("Shows the exact number of loans falling into each intersection[cite: 52].")
        else:
            ctab_pct = pd.crosstab(df['Rating'], df['Defaulted'], normalize='index') * 100
            st.markdown(r"### Conditional Probability Matrix ($P(\text{Column} | \text{Row})$)")
            st.dataframe(ctab_pct.style.background_gradient(cmap='Reds', axis=1).format("{:.1f}%"), use_container_width=True)
            st.caption(r"Row percentages force each row to sum to 100%. This perfectly represents $P(\text{Default} | \text{Rating})$[cite: 52].")

    with col_ct2:
        st.markdown("### Extracting the Math")
        
        # Interactive selector for the condition
        target_rating = st.radio("Select a condition (The 'Given' Event):", ['Low', 'High'])
        
        if "Counts" in view_type:
            st.markdown(f"To find $P(\\text{{Default}} | \\text{{{target_rating} Rating}})$ using raw counts, we restrict our universe to just the '{target_rating}' row[cite: 52].")
            
            st.latex(r"P(\text{Def} | \text{" + target_rating + r"}) = \frac{\text{Intersect count (" + target_rating + r" \& Def)}}{\text{Total count in " + target_rating + r" row}}")
            
            num = ctab.loc[target_rating, True]
            den = ctab.loc[target_rating, 'Total']
            st.latex(r"= \frac{" + f"{num}" + r"}{" + f"{den}" + r"} = \mathbf{" + f"{(num/den):.3f}" + r"}")
            
        else:
            st.markdown("When viewing Row Percentages, the conditional probability is calculated for you instantly!")
            val = ctab_pct.loc[target_rating, True]
            
            st.latex(r"P(\text{Default} | \text{" + target_rating + r" Rating}) = \mathbf{" + f"{val/100:.3f}" + r"}")
            
            if target_rating == 'Low':
                st.error("Notice how the heatmap instantly highlights that Low Rating loans are much more likely to default. This visual imbalance proves dependence.")
            else:
                st.success("Notice how the heatmap shows High Rating loans have a much lower default rate.")

# ==========================================
# TAB 4: DYNAMIC PROBABILITY TREES
# ==========================================
with tab4:
    st.header("4. Dynamic Probability Trees")
    st.info("💡 **Intuition:** A tree diagram maps out events sequentially. The thickness of the branches represents probability. The final outcome on the far right is the intersection ($A \cap B$), found by multiplying the branches together.")
    
    col_tr1, col_tr2 = st.columns([1, 2.5])
    
    with col_tr1:
        st.markdown("### Control the Universe")
        st.markdown("Adjust the underlying probabilities and watch the tree physically shift. *(Sliders are fully adjustable from 0.0 to 1.0)*.")
        
        p_high = st.slider("P(Rating = High):", 0.0, 1.0, 0.70, 0.05)
        p_low = 1.0 - p_high
        
        st.markdown("---")
        p_def_given_high = st.slider("P(Default | High Rating):", 0.0, 1.0, 0.10, 0.05)
        p_def_given_low = st.slider("P(Default | Low Rating):", 0.0, 1.0, 0.40, 0.05)
        
        # Calculate intersections
        p_high_def = p_high * p_def_given_high
        p_high_nodef = p_high * (1 - p_def_given_high)
        p_low_def = p_low * p_def_given_low
        p_low_nodef = p_low * (1 - p_def_given_low)

    with col_tr2:
        labels = [
            "Start (1.00)", 
            f"High<br>P(H) = {p_high:.2f}", 
            f"Low<br>P(L) = {p_low:.2f}", 
            f"No Def<br>P(H ∩ NoDef) = {p_high_nodef:.2f}", 
            f"Def<br>P(H ∩ Def) = {p_high_def:.2f}",
            f"No Def<br>P(L ∩ NoDef) = {p_low_nodef:.2f}", 
            f"Def<br>P(L ∩ Def) = {p_low_def:.2f}"
        ]
        
        # Branch/Link tooltips containing the conditional probability
        link_labels = [
            f"P(High) = {p_high:.2f}",
            f"P(Low) = {p_low:.2f}",
            f"P(NoDef | High) = {1 - p_def_given_high:.2f}",
            f"P(Def | High) = {p_def_given_high:.2f}",
            f"P(NoDef | Low) = {1 - p_def_given_low:.2f}",
            f"P(Def | Low) = {p_def_given_low:.2f}"
        ]
        
        source = [0, 0, 1, 1, 2, 2]
        target = [1, 2, 3, 4, 5, 6]
        value = [p_high, p_low, p_high_nodef, p_high_def, p_low_nodef, p_low_def]
        
        fig_tree = go.Figure(data=[go.Sankey(
            textfont=dict(color="black", size=14), # <-- Add this line
            node = dict(pad = 15, thickness = 20, line = dict(color = "black", width = 0.5), label = labels),
            link = dict(
                source = source, target = target, value = value,
                label = link_labels,  # Shows Conditional probabilities on Hover
                color = ['#A8D5E2', '#F9A875', '#A8D5E2', '#FF6961', '#F9A875', '#FF6961']
            )
        )])
        
        fig_tree.update_layout(title_text="Multiplication Rule Flow: P(Rating) * P(Default | Rating)", height=450, font_size=13)

    # --- NEW CODE: Dynamic Paper Coordinates for Sankey Streams ---
        # In Plotly 'paper' coordinates, y=0 is the BOTTOM and y=1 is the TOP.
        # We calculate the cumulative centers by stacking the probabilities from bottom to top.
        
        # 1st Level Branches (x = 0.25 is halfway between Node 0 and Nodes 1 & 2)
        y_low = p_low / 2
        y_high = p_low + (p_high / 2)
        
        # 2nd Level Branches (x = 0.75 is halfway between Nodes 1 & 2 and the final end nodes)
        y_low_def = p_low_def / 2
        y_low_nodef = p_low_def + (p_low_nodef / 2)
        y_high_def = p_low + (p_high_def / 2)
        y_high_nodef = p_low + p_high_def + (p_high_nodef / 2)

        # Styling to make the labels look like clean badges over the streams
        annotation_style = dict(
            xref="paper", yref="paper", 
            showarrow=False, 
            font=dict(size=12, color="black"), 
            bgcolor="rgba(255, 255, 255, 0.85)",
            bordercolor="gray",
            borderwidth=1,
            borderpad=4
        )

        # Add the dynamically calculated annotations
        fig_tree.add_annotation(x=0.25, y=y_high, text=f"P(H) = {p_high:.2f}", **annotation_style)
        fig_tree.add_annotation(x=0.25, y=y_low, text=f"P(L) = {p_low:.2f}", **annotation_style)
        
        fig_tree.add_annotation(x=0.75, y=y_high_nodef, text=f"P(NoDef|H) = {1-p_def_given_high:.2f}", **annotation_style)
        fig_tree.add_annotation(x=0.75, y=y_high_def, text=f"P(Def|H) = {p_def_given_high:.2f}", **annotation_style)
        fig_tree.add_annotation(x=0.75, y=y_low_nodef, text=f"P(NoDef|L) = {1-p_def_given_low:.2f}", **annotation_style)
        fig_tree.add_annotation(x=0.75, y=y_low_def, text=f"P(Def|L) = {p_def_given_low:.2f}", **annotation_style)
        # --------------------------------------------------------------

        st.plotly_chart(fig_tree, width='stretch')
        
        st.markdown("**The Multiplication Rule in Action:**")
        st.latex(r"P(\text{Low} \cap \text{Default}) = P(\text{Low}) \times P(\text{Default} | \text{Low})")
        st.latex(r"= " + f"{p_low:.2f} \\times {p_def_given_low:.2f} = \\mathbf{{{p_low_def:.3f}}}")

# # ==========================================
# # TAB 5: VENN VISUALIZER
# # ==========================================
# with tab5:
#     st.header("5. Venn Diagrams, Independence & Limitations")
#     st.info("💡 **Intuition:** A Venn diagram perfectly visualizes the Addition Rule and Mutual Exclusivity (when circles don't touch). \n\n⚠️ **WARNING:** You **CANNOT** use a Venn diagram to visually prove Independence. Independence is a strict mathematical equation ($P(A \cap B) = P(A)P(B)$). A diagram cannot easily show this proportion visually. Let's prove that below.")
    
#     st.markdown("### The Independence Checker")
#     st.markdown("Use the sliders to build your own universe. Watch how changing the **Overlap ($P(A \cap B)$)** determines whether the events are Dependent, Independent, or Mutually Exclusive.")
    
#     col_s1, col_s2, col_s3 = st.columns(3)
#     with col_s1:
#         p_a = st.slider("P(A) [Event A]", 0.0, 1.0, 0.40, 0.05, key="va")
#     with col_s2:
#         p_b = st.slider("P(B) [Event B]", 0.0, 1.0, 0.30, 0.05, key="vb")
#     with col_s3:
#         # Constrain intersection to valid probability boundaries
#         min_int = max(0.0, p_a + p_b - 1.0)
#         max_int = min(p_a, p_b)
#         default_int = np.clip(0.12, min_int, max_int)
#         p_int = st.slider("P(A ∩ B) [Overlap]", float(min_int), float(max_int), float(default_int), 0.01, key="vint")
        
#     p_union = p_a + p_b - p_int
#     p_neither = 1.0 - p_union
    
#     # Independence Logic
#     p_indep_target = p_a * p_b
#     if p_int == 0:
#         st.error(f"**Verdict: MUTUALLY EXCLUSIVE.** The overlap is exactly 0. They cannot happen together.")
#     elif abs(p_int - p_indep_target) < 0.001:
#         st.success(f"**Verdict: INDEPENDENT.** The overlap mathematically satisfies the Multiplication Rule! Knowing B gives no new info about A.\n\n$P(A \cap B) = P(A) \\times P(B) \\rightarrow ({p_int:.2f} = {p_a:.2f} \\times {p_b:.2f})$")
#     else:
#         st.warning(f"**Verdict: DEPENDENT.** The overlap does NOT satisfy the rule. Because they are not equal, they influence each other.\n\n$P(A \cap B) \\neq P(A) \\times P(B) \\rightarrow ({p_int:.2f} \\neq {p_indep_target:.2f})$")
    
#     st.markdown("---")
    
#     col_v1, col_v2 = st.columns([1, 1.2])
#     with col_v2:
#         st.markdown("### Component Highlighter")
#         highlight = st.radio("Select a component to highlight:", [
#             "Show P(A) [Entire Circle A]",
#             "Show P(B) [Entire Circle B]",
#             "Show A Only [P(A ∩ B')]",
#             "Show Intersection [P(A ∩ B)]",
#             "Show Union [P(A ∪ B)]"
#         ])
        
#         if "P(A)" in highlight:
#             color_a, color_b, color_int = "blue", "rgba(0,0,0,0)", "blue"
#             st.latex(r"P(A) = " + f"{p_a:.2f}")
#             st.markdown("The ENTIRE probability of Event A occurring. This includes the overlap! $P(A) = P(\text{A Only}) + P(\text{Overlap})$")
#         elif "P(B)" in highlight:
#             color_a, color_b, color_int = "rgba(0,0,0,0)", "orange", "orange"
#             st.latex(r"P(B) = " + f"{p_b:.2f}")
#             st.markdown("The ENTIRE probability of Event B occurring. This includes the overlap! $P(B) = P(\text{B Only}) + P(\text{Overlap})$")
#         elif "Only" in highlight:
#             color_a, color_b, color_int = "blue", "rgba(0,0,0,0)", "white"
#             st.latex(r"P(A \cap B') = " + f"{(p_a - p_int):.2f}")
#             st.markdown("This is Event A happening WITHOUT Event B. Notice it is the full $P(A)$ minus the intersection.")
#         elif "Intersection" in highlight:
#             color_a, color_b, color_int = "rgba(0,0,0,0)", "rgba(0,0,0,0)", "purple"
#             st.latex(r"P(A \cap B) = " + f"{p_int:.2f}")
#             st.markdown("Only the overlap. **Remember:** You cannot simply multiply $P(A)$ and $P(B)$ to find this unless the events are strictly **Independent**.")
#         elif "Union" in highlight:
#             color_a, color_b, color_int = "blue", "orange", "purple"
#             st.latex(r"P(A \cup B) = P(A) + P(B) - P(A \cap B)")
#             st.latex(r"P(A \cup B) = " + f"{p_a:.2f} + {p_b:.2f} - {p_int:.2f} = {p_union:.2f}")
#             st.markdown("The Addition Rule! Notice how if we simply added the full Blue and Orange circles, the middle purple piece would be counted twice. That is why we subtract $P(A \cap B)$.")

#     with col_v1:
#         fig_venn = go.Figure()
        
#         # Circle A
#         fig_venn.add_shape(type="circle", x0=1, y0=1, x1=3, y1=3, line_color="black", fillcolor=color_a, opacity=0.5)
#         # Circle B
#         fig_venn.add_shape(type="circle", x0=2, y0=1, x1=4, y1=3, line_color="black", fillcolor=color_b, opacity=0.5)
        
#         # Calculate EXACT mathematically perfect lens intersection
#         t_right = np.linspace(np.pi/3, -np.pi/3, 50)
#         x_right = 2 + np.cos(t_right)
#         y_right = 2 + np.sin(t_right)
        
#         t_left = np.linspace(4*np.pi/3, 2*np.pi/3, 50)
#         x_left = 3 + np.cos(t_left)
#         y_left = 2 + np.sin(t_left)
        
#         x_lens = np.concatenate([x_right, x_left])
#         y_lens = np.concatenate([y_right, y_left])
#         lens_path = "M " + " L ".join([f"{x:.4f} {y:.4f}" for x, y in zip(x_lens, y_lens)]) + " Z"
        
#         # Add the exact intersection shape
#         if highlight == "Show Intersection [P(A ∩ B)]" or highlight == "Show Union [P(A ∪ B)]":
#              fig_venn.add_shape(type="path", path=lens_path, line_width=0, fillcolor=color_int, opacity=0.6)
             
#         if highlight == "Show A Only [P(A ∩ B')]":
#              # We color the intersection white to perfectly hide the overlap and leave just the crescent
#              fig_venn.add_shape(type="path", path=lens_path, line_width=0, fillcolor="white", opacity=1.0)
             
#         # Text annotations
#         fig_venn.add_annotation(x=1.5, y=2, text=f"A Only<br>{(p_a - p_int):.2f}", showarrow=False, font=dict(size=14, color="black" if "Only" not in highlight else "blue"))
#         fig_venn.add_annotation(x=3.5, y=2, text=f"B Only<br>{(p_b - p_int):.2f}", showarrow=False, font=dict(size=14))
        
#         int_color = "white" if "Union" in highlight or "Intersection" in highlight else "black"
#         fig_venn.add_annotation(x=2.5, y=2, text=f"Overlap<br>{p_int:.2f}", showarrow=False, font=dict(size=14, color=int_color))
#         fig_venn.add_annotation(x=2.5, y=3.5, text=f"<b>Sample Space (Neither)</b>: {p_neither:.2f}", showarrow=False, font=dict(size=16))
        
#         fig_venn.update_xaxes(visible=False, range=[0, 5])
#         fig_venn.update_yaxes(visible=False, range=[0, 4])
#         fig_venn.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20))
        
#         st.plotly_chart(fig_venn, width='stretch')


# ==========================================
# TAB 5: VENN VISUALIZER
# ==========================================
with tab5:
    st.header("5. Venn Diagrams, Independence & Limitations")
    st.info("💡 **Intuition:** A Venn diagram perfectly visualizes the Addition Rule and Mutual Exclusivity (when circles don't touch). \n\n⚠️ **WARNING:** You **CANNOT** use a Venn diagram to visually prove Independence. Independence is a strict mathematical equation ($P(A \cap B) = P(A)P(B)$). A diagram cannot easily show this proportion visually. Let's prove that below.")
    
    st.markdown("### The Independence Checker")
    st.markdown("Use the sliders to build your own universe. Watch how changing the **Overlap ($P(A \cap B)$)** determines whether the events are Dependent, Independent, or Mutually Exclusive.")
    
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        p_a = st.slider("P(A) [Event A]", 0.0, 1.0, 0.40, 0.05, key="va")
    with col_s2:
        p_b = st.slider("P(B) [Event B]", 0.0, 1.0, 0.30, 0.05, key="vb")
    with col_s3:
        # Constrain intersection to valid probability boundaries
        min_int = max(0.0, p_a + p_b - 1.0)
        max_int = min(p_a, p_b)
        default_int = np.clip(0.12, min_int, max_int)
        p_int = st.slider("P(A ∩ B) [Overlap]", float(min_int), float(max_int), float(default_int), 0.01, key="vint")
        
    p_union = p_a + p_b - p_int
    p_neither = 1.0 - p_union
    
    # Independence Logic
    p_indep_target = p_a * p_b
    if p_int == 0:
        st.error(f"**Verdict: MUTUALLY EXCLUSIVE.** The overlap is exactly 0. They cannot happen together.")
    elif abs(p_int - p_indep_target) < 0.001:
        st.success(f"**Verdict: INDEPENDENT.** The overlap mathematically satisfies the Multiplication Rule! Knowing B gives no new info about A.\n\n$P(A \cap B) = P(A) \\times P(B) \\rightarrow ({p_int:.2f} = {p_a:.2f} \\times {p_b:.2f})$")
    else:
        st.warning(f"**Verdict: DEPENDENT.** The overlap does NOT satisfy the rule. Because they are not equal, they influence each other.\n\n$P(A \cap B) \\neq P(A) \\times P(B) \\rightarrow ({p_int:.2f} \\neq {p_indep_target:.2f})$")
    
    st.markdown("---")
    
    col_v1, col_v2 = st.columns([1, 1.2])
    with col_v2:
        st.markdown("### Component Highlighter")
        highlight = st.radio("Select a component to highlight:", [
            "P(A) [Entire Circle A]",
            "P(B) [Entire Circle B]",
            "A Only [P(A ∩ B')]",
            "B Only [P(A' ∩ B)]",
            "Intersection [P(A ∩ B)]",
            "Union [P(A ∪ B)]"
        ])
        
        if "P(A)" in highlight:
            color_a, color_b, color_int = "blue", "rgba(0,0,0,0)", "blue"
            st.latex(r"P(A) = " + f"{p_a:.2f}")
            st.markdown("The ENTIRE probability of Event A occurring. This includes the overlap! $P(A) = P(\\text{A Only}) + P(\\text{Overlap})$")
        elif "P(B)" in highlight:
            color_a, color_b, color_int = "rgba(0,0,0,0)", "orange", "orange"
            st.latex(r"P(B) = " + f"{p_b:.2f}")
            st.markdown("The ENTIRE probability of Event B occurring. This includes the overlap! $P(B) = P(\\text{B Only}) + P(\\text{Overlap})$")
        elif "A Only" in highlight:
            color_a, color_b, color_int = "blue", "rgba(0,0,0,0)", "white"
            st.latex(r"P(A \cap B') = " + f"{(p_a - p_int):.2f}")
            st.markdown("This is Event A happening WITHOUT Event B. Notice it is the full $P(A)$ minus the intersection.")
        elif "B Only" in highlight:
            color_a, color_b, color_int = "white", "orange", "white"
            st.latex(r"P(A \cap B') = " + f"{(p_b - p_int):.2f}")
            st.markdown("This is Event B happening WITHOUT Event A. Notice it is the full $P(B)$ minus the intersection.")
        elif "Intersection" in highlight:
            color_a, color_b, color_int = "rgba(0,0,0,0)", "rgba(0,0,0,0)", "purple"
            st.latex(r"P(A \cap B) = " + f"{p_int:.2f}")
            st.markdown("Only the overlap. **Remember:** You cannot simply multiply $P(A)$ and $P(B)$ to find this unless the events are strictly **Independent**.")
        elif "Union" in highlight:
            color_a, color_b, color_int = "blue", "orange", "purple"
            st.latex(r"P(A \cup B) = P(A) + P(B) - P(A \cap B)")
            st.latex(r"P(A \cup B) = " + f"{p_a:.2f} + {p_b:.2f} - {p_int:.2f} = {p_union:.2f}")
            st.markdown("The Addition Rule! Notice how if we simply added the full Blue and Orange circles, the middle purple piece would be counted twice. That is why we subtract $P(A \cap B)$.")

    with col_v1:
        fig_venn = go.Figure()
        
        # Add a boundary rectangle for the Universe (Sample Space S)
        fig_venn.add_shape(type="rect", x0=0.2, y0=0.2, x1=4.8, y1=3.8, line_color="black", line_width=2, fillcolor="rgba(240, 242, 246, 0.3)")
        fig_venn.add_annotation(x=0.4, y=3.6, text="<b>S</b> :1.0", showarrow=False, font=dict(size=18))
        
        # Circle A
        fig_venn.add_shape(type="circle", x0=1, y0=1, x1=3, y1=3, line_color="black", fillcolor=color_a, opacity=0.5)
        # Circle B
        fig_venn.add_shape(type="circle", x0=2, y0=1, x1=4, y1=3, line_color="black", fillcolor=color_b, opacity=0.5)
        
        # Calculate EXACT mathematically perfect lens intersection
        t_right = np.linspace(np.pi/3, -np.pi/3, 50)
        x_right = 2 + np.cos(t_right)
        y_right = 2 + np.sin(t_right)
        
        t_left = np.linspace(4*np.pi/3, 2*np.pi/3, 50)
        x_left = 3 + np.cos(t_left)
        y_left = 2 + np.sin(t_left)
        
        x_lens = np.concatenate([x_right, x_left])
        y_lens = np.concatenate([y_right, y_left])
        lens_path = "M " + " L ".join([f"{x:.4f} {y:.4f}" for x, y in zip(x_lens, y_lens)]) + " Z"
        
        # Add the exact intersection shape
        if highlight == "Intersection [P(A ∩ B)]" or highlight == "Union [P(A ∪ B)]":
             fig_venn.add_shape(type="path", path=lens_path, line_width=0, fillcolor=color_int, opacity=0.6)
             
        if highlight == "A Only [P(A ∩ B')]" or highlight == "B Only [P(A' ∩ B)]":
             # We color the intersection white to perfectly hide the overlap and leave just the crescent
             fig_venn.add_shape(type="path", path=lens_path, line_width=0, fillcolor="white", opacity=1.0)
             
        # Text annotations
        fig_venn.add_annotation(x=1.5, y=2, text=f"A Only<br>{(p_a - p_int):.2f}", showarrow=False, font=dict(size=14, color="black" if "A Only" not in highlight else "blue"))
        fig_venn.add_annotation(x=3.5, y=2, text=f"B Only<br>{(p_b - p_int):.2f}", showarrow=False, font=dict(size=14, color="black" if "B Only" not in highlight else "blue"))
        
        int_color = "white" if "Union" in highlight or "Intersection" in highlight else "black"
        fig_venn.add_annotation(x=2.5, y=2, text=f"Overlap<br>{p_int:.2f}", showarrow=False, font=dict(size=14, color=int_color))
        
        # Updated Sample Space annotation position
        fig_venn.add_annotation(x=2.5, y=3.5, text=f"<b>Sample Space (Neither A nor B)</b>: {p_neither:.2f}", showarrow=False, font=dict(size=16))
        
        fig_venn.update_xaxes(visible=False, range=[0, 5])
        fig_venn.update_yaxes(visible=False, range=[0, 4])
        fig_venn.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20))
        
        st.plotly_chart(fig_venn, use_container_width=True)