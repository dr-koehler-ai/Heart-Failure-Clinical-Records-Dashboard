# Heart Failure Clinical Records Dashboard – V1

This machine learning project uses clinical records from patients with heart failure to investigate mortality risk. It covers data preprocessing, exploratory data analysis, feature engineering, statistical testing, and predictive modeling for clinical risk stratification.

## Project Objective

Heart failure is one of the leading causes of hospitalization and mortality worldwide. Identifying patients at increased risk of death early may help physicians make treatment decisions and improve patient management.

This project investigates demographic and clinical variables associated with mortality in patients with heart failure. It combines exploratory data analysis (EDA), statistical methods, and machine learning to examine how routinely collected clinical data can inform clinical decision-making.

## Research Question

**Which demographic and clinical variables are associated with mortality in patients with heart failure?**

## Target Variable

The target variable for all analyses is `death_event`:

- **0:** Patient survived.
- **1:** Patient died during the follow-up period.

## Stakeholders

Cardiologists and hospital physicians could use the findings to identify high-risk patients and improve risk assessment at admission. Nursing staff could benefit from a better understanding of which patients require closer monitoring.

For hospital management, identifying high-risk patients may support resource allocation, particularly ICU capacity planning. Clinical researchers could use the findings to investigate prognostic factors, while healthcare AI and data science teams could build on them when developing predictive risk models.

## Potential Clinical Impact

Identifying clinical variables associated with mortality could help healthcare professionals recognize high-risk patients earlier, adjust monitoring intensity, and determine when to escalate care, including ICU admission. It could also inform the frequency of laboratory and clinical reassessments, improve risk stratification at hospital admission, and support resource allocation.

The project examines statistical associations. It does not establish causal relationships.

---

# Data Understanding

## Dataset Overview

**Dataset reference:**

Chicco, D., & Jurman, G. (2020). Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. *BMC Medical Informatics and Decision Making*, 20.

https://api.semanticscholar.org/CorpusID:211018036

The Heart Failure Clinical Records Dataset contains medical records from 299 patients treated at the Faisalabad Institute of Cardiology and the Allied Hospital in Faisalabad, Pakistan, between April and December 2015.

The cohort consists of 194 male and 105 female patients aged 40–95 years. All patients had left ventricular systolic dysfunction and a history of heart failure classified as NYHA class III or IV, indicating advanced-stage disease.

The dataset contains 13 clinical, physiological, and lifestyle-related variables, including numerical and binary variables. It records several biomarkers relevant to cardiovascular and organ function:

- **Creatinine phosphokinase (CPK):** An enzyme whose elevation may indicate muscle or cardiac injury.
- **Ejection fraction:** The percentage of blood pumped out of the left ventricle per heartbeat and a key measure of cardiac function.
- **Serum creatinine:** A marker of kidney function. Elevated levels may indicate renal impairment.
- **Serum sodium:** An electrolyte associated with fluid balance that may be affected in patients with heart failure.

The target variable, `death_event`, records whether a patient died during an average follow-up period of 130 days.

The dataset is commonly used for binary classification tasks, particularly mortality prediction in patients with heart failure, and provides a suitable basis for exploring machine learning in clinical risk stratification.

### Continuous Variables

- Age
- Creatinine phosphokinase (CPK)
- Ejection fraction
- Platelets
- Serum creatinine
- Serum sodium
- Follow-up time

### Binary Variables

- Anaemia
- Diabetes
- High blood pressure
- Sex
- Smoking
- Death event (target variable)

## Initial Data Quality Assessment

The initial data inspection covered dataset dimensions, variable types, descriptive statistics, and missing values.

The dataset contained no missing values. Exploratory analysis could therefore proceed without prior imputation.

## Outcome Distribution

Of the 299 patients in the dataset, 203 (67.9%) survived and 96 (32.1%) died during follow-up.

Both outcome classes are reasonably well represented, although the distribution shows a moderate class imbalance in favor of survivors.

This imbalance limits the usefulness of accuracy as a standalone performance metric. Subsequent predictive models should also be evaluated using precision, recall, F1-score, and ROC-AUC.

## Univariate Analysis

The univariate analysis examined differences in clinical characteristics between survivors and patients who died during follow-up.

Boxplots were used to compare the distributions of age, creatinine phosphokinase, ejection fraction, platelet count, and serum creatinine between the two outcome groups.

For binary clinical variables, the analysis compared the prevalence of anaemia, diabetes, hypertension, and smoking between survivors and non-survivors.

The purpose was to identify potential differences and develop hypotheses for statistical testing and predictive modeling.

### Key Findings

Patients who died during follow-up tended to be older and had lower ejection fractions and higher serum creatinine levels than survivors. These observations suggest potential associations between mortality, reduced cardiac function, and impaired renal function.

Diabetes, hypertension, smoking status, anaemia, platelet count, and creatinine phosphokinase showed smaller differences between the two groups.

These findings describe associations within the dataset and informed the subsequent statistical analysis and machine learning approach.

## Statistical Analysis

Statistical hypothesis testing examined whether the observed differences between survivors and non-survivors were statistically significant.

### Methods

For approximately normally distributed continuous variables, the analysis used Welch's t-test. For non-normally distributed variables, it used the Mann–Whitney U test.

The chi-square test of independence assessed associations between categorical clinical variables and mortality.

The significance level was set at α = 0.05.

The statistical analysis was exploratory. P-values indicate statistical significance but do not quantify clinical relevance. Effect sizes should therefore also be considered when interpreting the results.

## Results

### Continuous Variables

| Feature | Test | Statistic | p-value | Interpretation |
|---|---|---:|---:|---|
| Age | Welch t-test | 4.19 | <0.001 | Patients who died were significantly older |
| Ejection fraction | Welch t-test | -4.57 | <0.001 | Patients who died had significantly lower ejection fractions |
| Serum creatinine | Welch t-test | 4.15 | <0.001 | Patients who died had significantly higher creatinine levels |
| Creatinine phosphokinase | Mann–Whitney U | 10028 | 0.684 | No significant difference |
| Platelets | Welch t-test | -0.84 | 0.399 | No significant difference |
| Serum creatinine | Mann–Whitney U | 14190 | <0.001 | Non-parametric testing confirmed a significant difference |

### Categorical Variables

| Feature | Test | Chi-square statistic | p-value | Interpretation |
|---|---|---:|---:|---|
| Anaemia | Chi-square test | 1.04 | 0.307 | No significant association with mortality |
| Diabetes | Chi-square test | 0.00 | 1.000 | No significant association with mortality |
| High blood pressure | Chi-square test | 1.54 | 0.214 | No significant association with mortality |
| Smoking | Chi-square test | 0.01 | 0.932 | No significant association with mortality |

## Key Findings

Three clinical variables showed statistically significant associations with mortality:

- **Age:** Patients who died during follow-up were older.
- **Ejection fraction:** Lower values were associated with mortality, reflecting reduced cardiac function.
- **Serum creatinine:** Higher levels were associated with mortality, suggesting a relationship between impaired renal function and patient outcomes.

The analysis found no statistically significant associations for diabetes, smoking status, anaemia, high blood pressure, platelet count, or creatinine phosphokinase.

Effect-size analysis provided additional context for approximately normally distributed continuous variables. Age showed a moderate positive effect (Cohen's d = 0.56), while ejection fraction showed a moderate negative effect (Cohen's d = -0.60). Platelet count showed a negligible to small effect (Cohen's d = -0.11).

Since the analysis used the non-parametric Mann–Whitney U test for creatinine phosphokinase and serum creatinine, Cohen's d was not the primary effect-size measure for these variables.

The exploratory nature of the analysis and the number of univariate tests warrant caution when interpreting p-values. No formal correction for multiple testing was applied.

The next step used multivariable logistic regression to examine the predictors jointly.

---

# Multivariable Baseline Model

## Correlation Analysis

A Pearson correlation matrix served as an initial assessment of pairwise relationships between numerical variables.

The selected baseline clinical predictors showed no strong pairwise correlations. This suggests a low risk of severe multicollinearity, although pairwise correlations alone cannot rule it out.

Among the baseline variables, ejection fraction showed the strongest negative correlation with mortality, while serum creatinine and age showed the strongest positive correlations. These results were consistent with the univariate findings.

The variable `time` showed the strongest correlation with `death_event`. However, it was excluded from predictive modeling because it represents follow-up duration rather than a baseline clinical characteristic.

Follow-up duration would not be available at the time of the intended clinical risk assessment. Including it would therefore misrepresent the clinical prediction setting.

## Logistic Regression Baseline

A multivariable logistic regression model served as an interpretable baseline for mortality prediction.

### Predictor Variables

The model included the following clinical variables:

- Age
- Anaemia
- Creatinine phosphokinase
- Diabetes
- Ejection fraction
- High blood pressure
- Platelets
- Serum creatinine
- Sex
- Smoking status

The target variable was `death_event`, with 0 representing survival and 1 representing death.

### Train-Test Split

The dataset was divided into training and test sets using the following configuration:

- Training set: 70%
- Test set: 30%
- `random_state = 42`
- Stratification by target variable

Stratification preserved the mortality distribution across both sets.

No upsampling took place before the split. This prevented duplicated observations from entering both the training and test sets and preserved the independence of the held-out test data.

## Model Evaluation

The baseline logistic regression model achieved the following results:

| Metric | Result |
|---|---:|
| Accuracy | 0.74 |
| ROC-AUC | 0.75 |
| Precision – Death | 0.65 |
| Recall – Death | 0.45 |
| F1-score – Death | 0.53 |
| Precision – No Death | 0.77 |
| Recall – No Death | 0.89 |
| F1-score – No Death | 0.82 |

### Confusion Matrix

| Actual outcome | Predicted survival | Predicted death |
|---|---:|---:|
| Survival | 54 | 7 |
| Death | 16 | 13 |

The model correctly classified 54 of 61 survivors but identified only 13 of the 29 patients who died. It incorrectly classified seven survivors as deaths and 16 patients who died as survivors.

Performance was therefore considerably better for survivors than for patients with a fatal outcome.

## Clinical Interpretation

An overall accuracy of 74% is reasonable for a simple baseline model. However, accuracy alone does not adequately describe performance in this moderately imbalanced dataset.

The main limitation is a mortality recall of 45%. At the default classification threshold, the model identified fewer than half of the patients who subsequently died.

In clinical risk stratification, these false-negative predictions are particularly concerning because patients at increased risk could remain unidentified.

The ROC-AUC of 0.75 indicates moderate discriminatory ability. The model distinguishes between patients with and without a fatal outcome better than chance, but substantial overlap between the two groups remains.

The logistic regression model serves as an interpretable reference for further analysis rather than a prediction tool suitable for clinical use.

---

# Limitations

The dataset contains only 299 patients, which limits statistical power and model generalizability. All patients received treatment at two hospitals in Faisalabad, Pakistan. The cohort may therefore not represent other healthcare systems or patient populations.

The observational study design allows the identification of statistical associations but does not support causal conclusions. The analysis also involved multiple univariate hypothesis tests without formal correction for multiple testing.

Pairwise correlation provided an initial assessment of multicollinearity. Future analyses could use more formal diagnostic methods, such as the variance inflation factor (VIF).

Model evaluation relied on a single train-test split. Cross-validation would provide a more robust estimate of expected model performance.

The default classification threshold of 0.5 may not be appropriate for clinical mortality screening. Given its limited sensitivity for mortality, the current baseline model is not suitable for clinical use.

---

# Future Work

The next phase will compare the logistic regression baseline with alternative machine learning models and examine whether they can improve mortality detection.

Cross-validation will provide a more robust assessment of model performance. Further analyses will explore alternative classifiers, class weighting, and other approaches to handling class imbalance.

Threshold optimization will focus on the trade-off between sensitivity and specificity. Precision-recall analysis and model calibration will provide additional information about predictive performance.

Further work will also include formal multicollinearity diagnostics, model interpretability, and feature-importance analysis.

The primary goal is not to maximize overall accuracy, but to improve mortality detection while maintaining clinically acceptable false-positive rates.

---

# Conclusion

Older age, lower ejection fraction, and higher serum creatinine emerged as the most prominent variables associated with mortality in this cohort. Both exploratory and statistical analyses supported these findings.

The multivariable logistic regression model achieved an accuracy of 74% and a ROC-AUC of 0.75, indicating moderate discriminatory ability. However, it identified only 45% of patients who died during follow-up.

This result illustrates why overall accuracy alone is insufficient when evaluating clinical prediction models. A model may achieve reasonable accuracy while failing to identify a substantial proportion of high-risk patients.

The project provides an interpretable baseline for further machine learning experiments, with an emphasis on clinically relevant performance metrics rather than accuracy alone.
