import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Chapter Revision", layout="wide")

# ==========================================
# UI TABS
# ==========================================
tab_review, tab_practice = st.tabs(["📚 Chapter Review", "📝 Practice Questions"])

# ==========================================
# TAB 1: CHAPTER REVIEW
# ==========================================
with tab_review:
    st.header("📚 Chapter Review")
    st.markdown("This section reviews the key concepts, terms, and formulas from the chapter covering data display, center, spread, and location[cite: 18, 19].")

    # --- KEY TERMS EXPANDER ---
    with st.expander("📖 Glossary of Key Terms"):
        st.markdown("""
        * **Frequency:** The number of times a value of the data occurs[cite: 18].
        * **Relative Frequency:** The ratio of the number of times a value occurs to the number of all outcomes[cite: 18].
        * **Histogram:** A graphical representation of the distribution of data where x represents the data and y represents frequency or relative frequency, consisting of contiguous rectangles[cite: 18].
        * **Interquartile Range (IQR):** The range of the middle 50 percent of the data values, found by subtracting the first quartile from the third quartile[cite: 18].
        * **Mean (Arithmetic):** A measure of central tendency; for a sample it is the sum of values divided by the number of values in the sample, and similarly for a population[cite: 18].
        * **Mean (Geometric):** A measure of central tendency providing a measure of average geometric growth over multiple time periods[cite: 18].
        * **Median:** A number separating ordered data into halves; half the values are the same or smaller, and half are the same or larger[cite: 18].
        * **Midpoint:** The mean of an interval in a frequency table[cite: 18].
        * **Mode:** The value that appears most frequently in a set of data[cite: 18].
        * **Outlier:** An observation that does not fit the rest of the data[cite: 18].
        * **Percentile:** A number dividing ordered data into hundredths[cite: 18].
        * **Quartiles:** Numbers separating the data into quarters (the second quartile is the median)[cite: 18].
        * **Standard Deviation:** The square root of the variance, measuring how far data values are from their mean[cite: 18].
        * **Variance:** The mean of the squared deviations from the mean[cite: 18].
        """)

    # --- 2.1 DISPLAY DATA ---
    st.subheader("2.1 Display Data")
    st.markdown("""
    * **Stem-and-Leaf Plot:** Plots data so all values within a class remain visible, listing all values unlike a histogram[cite: 18].
    * **Line Graph:** Represents a set of data values in which a quantity varies with time, useful for finding general trends[cite: 18].
    * **Bar Graph:** Uses horizontal or vertical bars to show comparisons among categories (can be grouped or stacked)[cite: 18].
    * **Histogram:** A graphic version of a frequency distribution consisting of bars of equal width drawn adjacent to each other, typically used for large, continuous quantitative datasets[cite: 18].
    * **Frequency Polygon:** Graph used for large data sets with repeating data points, placing frequency on the y-axis and the data on the x-axis[cite: 18].
    * **Time Series Graph:** Helpful for looking at large amounts of data for one variable over a period of time[cite: 18].
    """)

    # --- 2.2 MEASURES OF LOCATION ---
    st.subheader("2.2 Measures of the Location of the Data")
    st.markdown("""
    * **Percentiles & Quartiles:** Percentiles divide rank-ordered data into 100 equal parts (e.g., $50^{th}$ percentile is greater than 50% of observations)[cite: 18]. Quartiles divide data into quarters: $Q_1$ ($25^{th}$ percentile), $Q_2$ ($50^{th}$ percentile/median), and $Q_3$ ($75^{th}$ percentile)[cite: 18].
    * **Interquartile Range (IQR):** Measures the middle 50 percent of data values ($IQR = Q_3 - Q_1$)[cite: 18].
    * **Outliers:** The IQR helps determine outliers using specific boundary formulas[cite: 18].
    """)
    with st.expander("Show Formulas for Location and Percentiles"):
        st.markdown("**Finding the ranking/position ($i$) of a percentile:**")
        st.latex(r"i = \left(\frac{k}{100}\right)(n + 1)")
        st.markdown("*(where $k$ is the percentile and $n$ is total number of data)[cite: 19]*")
        
        st.markdown("**Finding the percentile of a specific data value:**")
        st.latex(r"\text{Percentile} = \left(\frac{x + 0.5y}{n}\right)(100)")
        st.markdown("*(where $x$ is the number of values below it, $y$ is the number of values equal to it, and $n$ is the total number of data)[cite: 19]*")
        
        st.markdown("**Outlier Boundaries:**")
        st.latex(r"\text{Upper Bound} = Q_3 + IQR(1.5)")
        st.latex(r"\text{Lower Bound} = Q_1 - IQR(1.5)")
        st.markdown("*(Source:[cite: 19])*")

    # --- 2.3 MEASURES OF CENTER ---
    st.subheader("2.3 Measures of the Center of the Data")
    st.markdown("""
    * **Mean vs. Median:** The mean is the best estimate for the actual data set, but the median is the best measurement when a data set contains several outliers or extreme values[cite: 19].
    * **Mode:** Tells you the most frequently occurring datum in your data set[cite: 19].
    * **Grouped Data:** The mean can be approximated by finding the midpoint of each interval, multiplying by the frequency, summing them, and dividing by the total number of values[cite: 19].
    """)
    with st.expander("Show Formulas for Grouped Data Center"):
        st.markdown("**Mean of Grouped Data (using midpoints $m$ and frequencies $f$):**")
        st.latex(r"\mu = \frac{\sum fm}{\sum f}")
        st.markdown("*(Source:[cite: 19])*")

    # --- 2.4 SIGMA NOTATION ---
    st.subheader("2.4 Sigma Notation and Calculating the Arithmetic Mean")
    st.markdown("""
    * **Sigma Notation ($\Sigma$):** The Greek letter $\Sigma$ stands for summation, instructing you to sum all the values in the set[cite: 18].
    * Calculating the arithmetic mean involves using this summation notation to add all values and divide by the count[cite: 18].
    """)
    with st.expander("Show Formulas for Arithmetic Mean"):
        st.markdown("**Sample Mean ($\bar{x}$):**")
        st.latex(r"\bar{x} = \frac{\sum x_i}{n} = \frac{\text{Sum of all values in the sample}}{\text{Number of values in the sample}}")
        st.markdown("**Population Mean ($\mu$):**")
        st.latex(r"\mu = \frac{\sum x_i}{N} = \frac{\text{Sum of all values in the population}}{\text{Number of values in the population}}")
        st.markdown("*(Source:[cite: 18, 19])*")

    # --- 2.5 GEOMETRIC MEAN ---
    st.subheader("2.5 Geometric Mean")
    st.markdown("""
    * Used to find the average geometric growth or average rate of return over multiple time periods[cite: 18].
    """)
    with st.expander("Show Formula for Geometric Mean"):
        st.markdown("**Geometric Mean:**")
        st.latex(r"\tilde{x} = \left(\prod_{i=1}^{n} x_i\right)^{\frac{1}{n}} = \sqrt[n]{x_1 \cdot x_2 \cdots x_n} = (x_1 \cdot x_2 \cdots x_n)^{\frac{1}{n}}")
        st.markdown("*(Source:[cite: 19])*")

    # --- 2.6 SKEWNESS ---
    st.subheader("2.6 Skewness and the Mean, Median, and Mode")
    st.markdown("""
    * Looking at the distribution reveals the relationship between the mean, median, and mode[cite: 19].
    * Distributions can be left (negative) skewed, right (positive) skewed, or symmetrical[cite: 19].
    """)
    with st.expander("Show Formulas for Skewness and Coefficient of Variation"):
        st.markdown("**Skewness Formula:**")
        st.latex(r"a_3 = \sum\frac{(x_i - \bar{x})^3}{n s^3}")
        st.markdown("**Coefficient of Variation (CV):**")
        st.latex(r"CV = \frac{s}{\bar{x}} \cdot 100 \quad (\text{conditioned upon } \bar{x} \neq 0)")
        st.markdown("*(Source:[cite: 19])*")

    # --- 2.7 MEASURES OF SPREAD ---
    st.subheader("2.7 Measures of the Spread of the Data")
    st.markdown("""
    * **Standard Deviation:** Helps calculate the spread of data and allows us to compare individual data or classes to the data set mean numerically[cite: 19].
    * There are different equations depending on whether you are calculating the standard deviation of a sample or a population[cite: 19]. For a sample standard deviation, the denominator is $n-1$[cite: 19].
    """)
    with st.expander("Show Formulas for Spread"):
        st.markdown("**Sample Standard Deviation ($s$):**")
        st.latex(r"s = \sqrt{\frac{\sum (x - \bar{x})^2}{n - 1}} \quad \text{or} \quad s = \sqrt{\frac{\sum f(x - \bar{x})^2}{n - 1}}")
        st.markdown("**Population Standard Deviation ($\sigma$):**")
        st.latex(r"\sigma = \sqrt{\frac{\sum (x - \mu)^2}{N}} \quad \text{or} \quad \sigma = \sqrt{\frac{\sum f(x - \mu)^2}{N}}")
        st.markdown("**Sample Standard Deviation (Grouped Data using midpoints $m$):**")
        st.latex(r"s_x = \sqrt{\frac{\sum fm^2}{n} - \bar{x}^2}")
        st.markdown("*(Source:[cite: 19])*")


# ==========================================
# TAB 2: PRACTICE QUESTIONS
# ==========================================
with tab_practice:
    st.header("📝 Practice Questions")
    st.markdown("Test your understanding across all sections. These questions focus on the *process* of statistical calculations.")

    # --- Question 1 (Section 2.1) ---
    st.markdown("---")
    st.markdown("### Question 1: Display Data (Cumulative Relative Frequency)")
    st.markdown("In a frequency table representing the number of cars sold in one week by 65 salespersons, the columns include Frequency, Relative Frequency, and Cumulative Relative Frequency[cite: 3].")
    st.markdown("**How is the Cumulative Relative Frequency for a specific data value calculated mathematically?**")
    
    q1_options = [
        r"A) By dividing the frequency of that row by the total number of observations.",
        r"B) By adding the relative frequency of the current row to the cumulative relative frequency of the previous row.",
        r"C) By multiplying the midpoint of the interval by the relative frequency."
    ]
    
    q1_choice = st.radio("Select the correct process (2.1):", q1_options, index=None, key="q1_radio")
    if st.button("Check Answer 1", key="q1_btn"):
        st.session_state['q1_submitted'] = True
        
    if st.session_state.get('q1_submitted', False):
        if q1_choice == q1_options[1]:
            st.success("✅ **Correct!** Cumulative relative frequency is the accumulation of previous relative frequencies. You add the current relative frequency to the running total of previous outcomes[cite: 3, 18].")
        else:
            st.error("❌ **Incorrect.** Option A describes standard Relative Frequency. Option C is the setup for finding the mean of grouped data. Cumulative means summing the relative frequencies sequentially[cite: 18].")

    # --- Question 2 (Section 2.2) ---
    st.markdown("---")
    st.markdown("### Question 2: Location of Data (Percentiles)")
    st.markdown("Listed are 29 ages for Academy Award winning best actors in order from smallest to largest. You are asked to find the $40^{th}$ percentile[cite: 8].")
    st.markdown("**Which of the following represents the correct formula setup to find the *ranking or position index* ($i$) of this percentile?**")
    
    q2_options = [
        r"A) $i = \left(\frac{40}{100}\right)(29)$",
        r"B) $i = \left(\frac{40}{100}\right)(29 + 1)$",
        r"C) $i = \left(\frac{29}{100}\right)(40 + 1)$"
    ]
    
    q2_choice = st.radio("Select the correct setup (2.2):", q2_options, index=None, key="q2_radio")
    if st.button("Check Answer 2", key="q2_btn"):
        st.session_state['q2_submitted'] = True
        
    if st.session_state.get('q2_submitted', False):
        if q2_choice == q2_options[1]:
            st.success("✅ **Correct!** The ranking position formula is $i = (\frac{k}{100})(n + 1)$, where $k$ is the percentile (40) and $n$ is the total number of data points (29)[cite: 19].")
        else:
            st.error("❌ **Incorrect.** Remember the formula for the position index is $i = (\frac{k}{100})(n + 1)$. We must add 1 to the total number of data points $n$[cite: 19].")

    # --- Question 3 (Section 2.3) ---
    st.markdown("---")
    st.markdown("### Question 3: Center of Data (Grouped Mean)")
    st.markdown("You are given a frequency table showing grades in intervals (e.g., 49.5-59.5 has a frequency of 2, 59.5-69.5 has a frequency of 3, etc.)[cite: 9].")
    st.markdown("**Because you lack specific data values, how must you calculate the approximate mean?**")
    
    q3_options = [
        r"A) $\frac{\sum fm}{\sum f}$, where $m$ is the midpoint of each interval.",
        r"B) $\frac{\text{Highest Boundary} + \text{Lowest Boundary}}{2}$",
        r"C) $\frac{\sum f}{n}$, where $f$ is the frequency."
    ]
    
    q3_choice = st.radio("Select the correct setup (2.3):", q3_options, index=None, key="q3_radio")
    if st.button("Check Answer 3", key="q3_btn"):
        st.session_state['q3_submitted'] = True
        
    if st.session_state.get('q3_submitted', False):
        if q3_choice == q3_options[0]:
            st.success("✅ **Correct!** The mean for grouped data is approximated by finding the midpoint of each interval ($m$), multiplying by the frequency ($f$), summing these values, and dividing by the sum of the frequencies[cite: 19].")
        else:
            st.error("❌ **Incorrect.** The mean of grouped data requires using the midpoints of the intervals as representative values, multiplying them by their frequencies, and dividing by the total frequency ($\sum f$)[cite: 19].")

    # --- Question 4 (Section 2.4) ---
    st.markdown("---")
    st.markdown("### Question 4: Sigma Notation & Arithmetic Mean")
    st.markdown("A customer protection service obtained 8 bags of candy and recorded their individual weights ($x_1, x_2, ... x_8$) to determine the mean[cite: 10, 11].")
    st.markdown("**Which formula correctly uses Sigma notation ($\Sigma$) to represent the sample arithmetic mean of these bags?**")
    
    q4_options = [
        r"A) $\bar{x} = \sum_{i=1}^{8} (x_i - 1)$",
        r"B) $\bar{x} = \frac{\sum_{i=1}^{8} x_i}{8}$",
        r"C) $\bar{x} = \frac{\sum_{i=1}^{8} x_i}{8 - 1}$"
    ]
    
    q4_choice = st.radio("Select the correct formula (2.4):", q4_options, index=None, key="q4_radio")
    if st.button("Check Answer 4", key="q4_btn"):
        st.session_state['q4_submitted'] = True
        
    if st.session_state.get('q4_submitted', False):
        if q4_choice == q4_options[1]:
            st.success("✅ **Correct!** The arithmetic mean for a sample is the sum of all values ($\sum x_i$) divided by the number of values in the sample ($n=8$)[cite: 18].")
        else:
            st.error("❌ **Incorrect.** Sigma ($\Sigma$) means to sum the values. The arithmetic mean divides the total sum by $n$ (not $n-1$, which is used for sample variance)[cite: 18, 19].")

    # --- Question 5 (Section 2.5) ---
    st.markdown("---")
    st.markdown("### Question 5: Geometric Mean")
    st.markdown("You are asked to find the geometric mean of the data set: `5, 10, 20`[cite: 13].")
    st.markdown("**Which of the following represents the correct mathematical calculation process based on the Geometric Mean formula?**")
    
    q5_options = [
        r"A) $\frac{5 + 10 + 20}{3}$",
        r"B) $\sqrt{5 \cdot 10 \cdot 20}$",
        r"C) $\sqrt[3]{5 \cdot 10 \cdot 20}$"
    ]
    
    q5_choice = st.radio("Select the correct setup (2.5):", q5_options, index=None, key="q5_radio")
    if st.button("Check Answer 5", key="q5_btn"):
        st.session_state['q5_submitted'] = True
        
    if st.session_state.get('q5_submitted', False):
        if q5_choice == q5_options[2]:
            st.success("✅ **Correct!** The geometric mean formula takes the $n^{th}$ root of the product of $n$ numbers. Since there are 3 numbers ($n=3$), we multiply them together and take the cube root[cite: 19].")
        else:
            st.error("❌ **Incorrect.** Option A is the arithmetic mean. Option B uses a square root instead of a cube root. The geometric mean requires the $n^{th}$ root of the product of the terms[cite: 19].")

    # --- Question 6 (Section 2.6) ---
    st.markdown("---")
    st.markdown("### Question 6: Skewness")
    st.markdown("When analyzing data distribution shapes, you discover a distribution is skewed to the left[cite: 13].")
    st.markdown("**What is the typical relationship between the mean and the median when data are skewed left?**")
    
    q6_options = [
        r"A) Mean $\approx$ Median",
        r"B) Mean $>$ Median",
        r"C) Mean $<$ Median"
    ]
    
    q6_choice = st.radio("Select the correct relationship (2.6):", q6_options, index=None, key="q6_radio")
    if st.button("Check Answer 6", key="q6_btn"):
        st.session_state['q6_submitted'] = True
        
    if st.session_state.get('q6_submitted', False):
        if q6_choice == q6_options[2]:
            st.success("✅ **Correct!** In a left-skewed (negative) distribution, extreme low values pull the arithmetic mean to the left, making it smaller than the median[cite: 19].")
        else:
            st.error("❌ **Incorrect.** A symmetrical distribution has a mean $\approx$ median. A right-skewed distribution has a mean $>$ median. In a left-skewed distribution, the mean is pulled lower than the median[cite: 19].")

    # --- Question 7 (Section 2.7) ---
    st.markdown("---")
    st.markdown("### Question 7: Measures of Spread")
    st.markdown("You are analyzing the distances between 20 retail stores and a distribution center. You need to calculate the sample standard deviation ($s$)[cite: 16].")
    st.markdown("**Which setup correctly represents the formula for the sample standard deviation?**")
    
    q7_options = [
        r"A) $s = \sqrt{\frac{\sum (x - \bar{x})^2}{20 - 1}}$",
        r"B) $s = \sqrt{\frac{\sum (x - \bar{x})^2}{20}}$",
        r"C) $s = \frac{\sum (x - \bar{x})^2}{20 - 1}$"
    ]
    
    q7_choice = st.radio("Select the correct setup (2.7):", q7_options, index=None, key="q7_radio")
    if st.button("Check Answer 7", key="q7_btn"):
        st.session_state['q7_submitted'] = True
        
    if st.session_state.get('q7_submitted', False):
        if q7_choice == q7_options[0]:
            st.success("✅ **Correct!** For a *sample* standard deviation, we sum the squared deviations, divide by $n - 1$ (which is $20 - 1$), and then take the square root[cite: 19].")
        else:
            st.error("❌ **Incorrect.** Option B shows the denominator for a *population* standard deviation ($N$). Option C is the formula for sample *variance* because it is missing the square root[cite: 19].")