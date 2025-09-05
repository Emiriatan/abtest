# A/B Testing Step-by-Step Methodology

## Overview
This document outlines a comprehensive approach to A/B testing hypothesis testing using the Cookie Cats dataset as an example, based on Ekrem Bayar's methodology from Kaggle. The methodology follows statistical best practices for analyzing the impact of moving the game gate from level 30 to level 40 on player retention and engagement.

## A/B Testing Process (From Kaggle Notebook)
1. **Understanding business problem & data**
2. **Detect and resolve problems in the data** (Missing Value, Outliers, Unexpected Value)
3. **Look summary stats and plots**
4. **Apply hypothesis testing and check assumptions**
   - Check Normality & Homogeneity
   - Apply tests (Shapiro, Levene Test, T-Test, Welch Test, Mann Whitney U Test)
5. **Evaluate the results**
6. **Make inferences**
7. **Recommend business decision to your customer/director/ceo etc.**

## 1. Data Understanding and Preparation

### 1.1 Dataset Structure
- **Control Group**: gate_30 (44,700 users)
- **Treatment Group**: gate_40 (45,489 users)
- **Key Metrics**:
  - `retention_1`: 1-day retention rate (boolean)
  - `retention_7`: 7-day retention rate (boolean)
  - `sum_gamerounds`: Total game rounds played (numeric)

### 1.2 Data Quality Checks
```python
# Check for missing values
df.isnull().sum()

# Verify group sizes
df['version'].value_counts()

# Check data types
df.dtypes

# Remove duplicates if any
df.drop_duplicates(inplace=True)
```

## 2. Exploratory Data Analysis (EDA)

### 2.1 Descriptive Statistics
```python
# Basic statistics for each group
control_stats = df[df['version'] == 'gate_30'].describe()
treatment_stats = df[df['version'] == 'gate_40'].describe()

# Retention rates by group
retention_1_rates = df.groupby('version')['retention_1'].mean()
retention_7_rates = df.groupby('version')['retention_7'].mean()
```

### 2.2 Visual Analysis
```python
# Distribution of game rounds
plt.figure(figsize=(12, 6))
sns.histplot(data=df, x='sum_gamerounds', hue='version', bins=50)
plt.title('Distribution of Game Rounds by Version')
plt.show()

# Retention rate comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(x='version', y='retention_1', data=df, ax=ax1)
sns.barplot(x='version', y='retention_7', data=df, ax=ax2)
plt.tight_layout()
plt.show()
```

## 3. Hypothesis Testing Framework

### 3.1 A/B Testing Assumptions and Steps

**Assumptions:**
- Check normality
- If Normal Distribution, check homogeneity

**Steps:**
1. Split & Define Control Group & Test Group
2. Apply Shapiro Test for normality
3. If parametric apply Levene Test for homogeneity of variances
4. If Parametric + homogeneity of variances apply T-Test
5. If Parametric - homogeneity of variances apply Welch Test
6. If Non-parametric apply Mann Whitney U Test directly

### 3.2 Formulating Hypotheses

**For A/B Testing:**
- H₀: A == B (No difference between groups)
- H₁: A != B (Significant difference between groups)

**For 1-day retention:**
- H₀: μ₁ = μ₂ (No difference in 1-day retention between groups)
- H₁: μ₁ ≠ μ₂ (Significant difference in 1-day retention between groups)

**For 7-day retention:**
- H₀: μ₁ = μ₂ (No difference in 7-day retention between groups)
- H₁: μ₁ ≠ μ₂ (Significant difference in 7-day retention between groups)

### 3.3 Choosing the Right Test

**For retention rates (proportions):**
- Use **Z-test for two proportions** or **Chi-square test**
- Sample size > 30 in both groups
- Binary outcome (retained vs not retained)

**For game rounds (continuous data):**
- Use **Mann-Whitney U test** (non-parametric)
- Data is likely not normally distributed
- Robust to outliers

### 3.4 Practical A/B Testing Function (From Notebook)

```python
def AB_Test(dataframe, group, target):
    # Packages
    from scipy.stats import shapiro
    import scipy.stats as stats
    
    # Split A/B
    groupA = dataframe[dataframe[group] == "A"][target]
    groupB = dataframe[dataframe[group] == "B"][target]
    
    # Assumption: Normality
    ntA = shapiro(groupA)[1] < 0.05
    ntB = shapiro(groupB)[1] < 0.05
    # H0: Distribution is Normal! - False
    # H1: Distribution is not Normal! - True
    
    if (ntA == False) & (ntB == False):
        # "H0: Normal Distribution"
        # Parametric Test
        # Assumption: Homogeneity of variances
        leveneTest = stats.levene(groupA, groupB)[1] < 0.05
        # H0: Homogeneity: False
        # H1: Heterogeneous: True
        
        if leveneTest == False:
            # Homogeneity
            ttest = stats.ttest_ind(groupA, groupB, equal_var=True)[1]
            # H0: M1 == M2 - False
            # H1: M1 != M2 - True
        else:
            # Heterogeneous
            ttest = stats.ttest_ind(groupA, groupB, equal_var=False)[1]
            # H0: M1 == M2 - False
            # H1: M1 != M2 - True
    else:
        # Non-Parametric Test
        ttest = stats.mannwhitneyu(groupA, groupB)[1]
        # H0: M1 == M2 - False
        # H1: M1 != M2 - True
    
    # Result
    temp = pd.DataFrame({
        "AB Hypothesis":[ttest < 0.05],
        "p-value":[ttest]
    })
    temp["Test Type"] = np.where((ntA == False) & (ntB == False), "Parametric", "Non-Parametric")
    temp["AB Hypothesis"] = np.where(temp["AB Hypothesis"] == False, "Fail to Reject H0", "Reject H0")
    temp["Comment"] = np.where(temp["AB Hypothesis"] == "Fail to Reject H0", 
                               "A/B groups are similar!", "A/B groups are not similar!")
    
    # Columns
    if (ntA == False) & (ntB == False):
        temp["Homogeneity"] = np.where(leveneTest == False, "Yes", "No")
        temp = temp[["Test Type", "Homogeneity","AB Hypothesis", "p-value", "Comment"]]
    else:
        temp = temp[["Test Type","AB Hypothesis", "p-value", "Comment"]]
    
    # Print Hypothesis
    print("# A/B Testing Hypothesis")
    print("H0: A == B")
    print("H1: A != B", "\n")
    
    return temp
```

## 4. Statistical Testing Implementation

### 4.1 Testing Retention Rates

```python
from statsmodels.stats.proportion import proportions_ztest
import scipy.stats as stats

# Prepare data for retention tests
control_retention1 = df[df['version'] == 'gate_30']['retention_1']
treatment_retention1 = df[df['version'] == 'gate_40']['retention_1']

# Count successes and total observations
control_success = control_retention1.sum()
control_total = len(control_retention1)
treatment_success = treatment_retention1.sum()
treatment_total = len(treatment_retention1)

# Z-test for two proportions
count = np.array([control_success, treatment_success])
nobs = np.array([control_total, treatment_total])
z_stat, p_value = proportions_ztest(count, nobs)

print(f"Z-statistic: {z_stat:.4f}")
print(f"P-value: {p_value:.4f}")
```

### 4.2 Testing Game Rounds

```python
from scipy.stats import mannwhitneyu

# Mann-Whitney U test for game rounds
control_rounds = df[df['version'] == 'gate_30']['sum_gamerounds']
treatment_rounds = df[df['version'] == 'gate_40']['sum_gamerounds']

# Perform test
statistic, p_value = mannwhitneyu(control_rounds, treatment_rounds, alternative='two-sided')

print(f"Mann-Whitney U statistic: {statistic:.4f}")
print(f"P-value: {p_value:.4f}")
```

## 5. Confidence Intervals and Effect Size

### 5.1 Calculating Confidence Intervals

```python
# For retention rates
def proportion_ci(successes, total, confidence=0.95):
    p = successes / total
    z = stats.norm.ppf((1 + confidence) / 2)
    se = np.sqrt(p * (1 - p) / total)
    ci_lower = p - z * se
    ci_upper = p + z * se
    return ci_lower, ci_upper

# Calculate for both groups
control_ci = proportion_ci(control_success, control_total)
treatment_ci = proportion_ci(treatment_success, treatment_total)
```

### 5.2 Effect Size Calculation

```python
# Cohen's h for proportion differences
def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))

# Calculate effect size
p1 = control_success / control_total
p2 = treatment_success / treatment_total
effect_size = cohens_h(p1, p2)
```

## 6. Interpretation and Decision Making

### 6.1 Statistical Significance
- **Significance level**: α = 0.05
- **Decision rule**: Reject H₀ if p-value < α
- **Confidence level**: 95%

### 6.2 Practical Significance
- **Minimum Detectable Effect (MDE)**: Pre-determined based on business context
- **Effect size interpretation**:
  - Small: |h| < 0.2
  - Medium: 0.2 ≤ |h| < 0.5
  - Large: |h| ≥ 0.5

## 7. Results Summary and Reporting

### 7.1 Key Findings Template

```
A/B Test Results Summary
========================

Test: Cookie Cats Gate Placement (30 vs 40)
Sample Size: Control (n=44,700), Treatment (n=45,489)

1-Day Retention:
- Control: XX.X% (95% CI: [XX.X%, XX.X%])
- Treatment: XX.X% (95% CI: [XX.X%, XX.X%])
- Difference: XX.X percentage points
- P-value: X.XXXX
- Effect Size (Cohen's h): X.XX

7-Day Retention:
- Control: XX.X% (95% CI: [XX.X%, XX.X%])
- Treatment: XX.X% (95% CI: [XX.X%, XX.X%])
- Difference: XX.X percentage points
- P-value: X.XXXX
- Effect Size (Cohen's h): X.XX

Game Rounds (Median):
- Control: XXX
- Treatment: XXX
- P-value: X.XXXX

Conclusion: [Business decision based on results]
```

## 8. Best Practices and Considerations

### 8.1 Sample Size Requirements
- Use power analysis to determine minimum sample size
- Typically aim for 80% power (β = 0.2)
- Consider expected effect size and variability

### 8.2 Assumptions Checking
- **Independence**: Users are randomly assigned
- **Normality**: Check distribution for parametric tests
- **Equal variance**: Check homogeneity of variance
- **Randomization**: Verify proper random assignment

### 8.3 Multiple Testing Correction
- **Bonferroni correction**: α/k for k tests
- **False Discovery Rate (FDR)**: Control for multiple comparisons
- **Hierarchical testing**: Test primary hypothesis first

## 9. Advanced Considerations

### 9.1 Segmentation Analysis
- Analyze results by user segments (new vs existing, high vs low engagement)
- Check for heterogeneous treatment effects
- Subgroup analysis with appropriate sample sizes

### 9.2 Time Series Analysis
- Monitor metrics over time
- Check for novelty effects or learning curves
- Analyze long-term vs short-term impacts

### 9.3 Business Impact Assessment
- Calculate ROI and business value
- Consider implementation costs
- Evaluate user experience implications

## 10. Code Implementation Tips

### 10.1 Reproducibility
- Set random seeds for reproducible results
- Document all data cleaning steps
- Version control analysis code

### 10.2 Error Handling
- Handle edge cases and missing data
- Validate input data quality
- Implement robust error checking

### 10.3 Performance Optimization
- Use efficient data structures
- Optimize memory usage for large datasets
- Consider parallel processing for computationally intensive tasks

This methodology provides a comprehensive framework for conducting rigorous A/B tests and making data-driven decisions based on statistical evidence.

## Key Findings from Cookie Cats Analysis

### Business Insights from the Notebook
1. **User Behavior Patterns:**
   - 3,994 users installed the game but never played it
   - Most users played the game at early stages and didn't progress
   - The number of users decreases as levels progress
   - Only 642 users reached level 30, and 505 users reached level 40

2. **Retention Challenges:**
   - 55% of players didn't play the game 1 day after installing
   - 81% of players didn't play the game 7 days after installing
   - Only 14% of total users played the game both 1 day and 7 days after installing

3. **A/B Test Results:**
   - **Gate 30 (Control)**: 44,700 users
   - **Gate 40 (Treatment)**: 45,489 users
   - **Statistical Finding**: Non-parametric Mann Whitney U test showed significant difference (p-value: 0.0254)
   - **Conclusion**: A/B groups are not similar - there is a statistically significant difference

4. **Retention Comparison:**
   - **1-day retention**: Gate 30 (44.82%) vs Gate 40 (44.23%)
   - **7-day retention**: Gate 30 (19.02%) vs Gate 40 (18.20%)
   - **Business Recommendation**: Keep the gate at level 30 for better player retention

### Practical Recommendations
- **Game Design**: The gate at level 30 shows better retention rates than level 40
- **User Engagement**: Investigate why users churn at early stages
- **Data Collection**: Continue monitoring user behavior and collect more data
- **Business Decision**: Based on the analysis, the gate should remain at level 30

### Code Implementation Tips
- The notebook provides a complete, reusable A/B testing function
- Function automatically selects appropriate statistical tests based on data assumptions
- Results are presented in a business-friendly format with clear recommendations
- The approach handles both parametric and non-parametric scenarios

This real-world example demonstrates how statistical A/B testing can directly inform business decisions in game development and user experience optimization.