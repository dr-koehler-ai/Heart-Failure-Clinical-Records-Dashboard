# Mortality Prediction in Patients with Heart Failure – V2

## Project Overview

This project compares several machine learning models for predicting mortality in patients with heart failure using clinical information available at baseline.

It builds on the exploratory data analysis and statistical findings from V1. The second phase focuses on model development and comparison, clinically relevant performance metrics, class imbalance, and classification thresholds. It also examines model stability through cross-validation, potential target leakage, and limitations that affect clinical applicability.

The project serves as an educational portfolio project rather than a clinically validated decision-support system.

## Clinical Objective

The objective is to identify patients with heart failure who may be at increased risk of death during follow-up.

In a clinical screening or early-warning setting, failing to identify a high-risk patient may have more serious consequences than generating an additional false-positive alert. For this reason, **recall (sensitivity) for the positive class** was selected as the primary evaluation metric.

Precision was also considered. Too many false-positive alerts could increase staff workload and contribute to alert fatigue in an already resource-constrained healthcare system.

## Dataset

The project uses the Heart Failure Clinical Records Dataset described by Chicco and Jurman:

> Chicco D, Jurman G. Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. *BMC Medical Informatics and Decision Making*. 2020;20:16.

The dataset contains clinical records from 299 patients with heart failure.

### Outcome Distribution

Of the 299 patients, 203 (67.9%) survived and 96 (32.1%) died during follow-up.

The distribution shows a moderate class imbalance in favor of survivors. Accuracy alone is therefore insufficient for assessing model performance.

### Target Variable

The target variable is `death_event`:

- `0`: Patient survived during follow-up.
- `1`: Patient died during follow-up.

### Predictor Variables

The models use 11 demographic, clinical, laboratory, and lifestyle variables available at baseline:

- Age
- Anaemia
- Creatinine phosphokinase
- Diabetes
- Ejection fraction
- High blood pressure
- Platelets
- Serum creatinine
- Serum sodium
- Sex
- Smoking status

The dataset includes both continuous and binary predictors.

## Feature Exclusions and Leakage Prevention

Two variables were excluded from predictive modeling.

### `Unnamed: 0`

This variable is a technical row index with no clinical meaning.

### `time`

The variable `time` records follow-up duration. It does not represent information available at the time of the initial clinical assessment.

Including this variable could introduce target leakage, as it contains information collected after the intended prediction point. All predictive models therefore exclude follow-up duration.

## Data Preparation

The dataset was divided into a training set (75%) and a test set (25%). Stratification preserved the outcome distribution across both sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)
```

All models used the same train-test split to ensure a consistent comparison.

Feature scaling was not retained because the final selection of models consisted of Gaussian Naive Bayes and tree-based algorithms, which did not require scaling for this analysis.

## Models

The analysis compared five classification models:

1. Gaussian Naive Bayes
2. Decision Tree
3. Tuned Decision Tree
4. Random Forest
5. XGBoost

Gaussian Naive Bayes served as a simple baseline. Since the dataset contains both continuous and binary predictors, not all features meet the model's Gaussian distribution assumption.

Hyperparameter tuning used `GridSearchCV` with five-fold cross-validation. Recall served as the refitting metric, reflecting the clinical priority of reducing false-negative predictions.

## Test-Set Performance

All models were evaluated on the same held-out test set.

| Model | F1 | Recall | Accuracy | Precision |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.250 | 0.167 | 0.680 | 0.500 |
| Decision Tree | 0.538 | 0.583 | 0.680 | 0.500 |
| Tuned Decision Tree | 0.512 | 0.458 | 0.720 | 0.579 |
| Random Forest | 0.578 | 0.542 | 0.747 | 0.619 |
| XGBoost | 0.478 | 0.458 | 0.680 | 0.500 |

At the default classification threshold of 0.50, the Decision Tree achieved the highest recall. However, its precision was only 0.500, and its accuracy did not exceed the majority-class baseline of 68%.

The Random Forest achieved slightly lower recall but performed best in terms of F1-score, precision, accuracy, ROC-AUC, and PR-AUC. It therefore offered the most suitable preliminary balance between the evaluated metrics for the defined clinical objective.

This does not mean that the model is suitable for clinical use.

## Confusion Matrix Interpretation

At the default threshold of 0.50, the unweighted Random Forest produced the following results:

| Actual outcome | Predicted survival | Predicted death |
|---|---:|---:|
| Survival | 43 | 8 |
| Death | 11 | 13 |

The model correctly identified 13 of 24 death events, corresponding to a recall of 54.2%. It missed 11 death events and incorrectly classified eight survivors as high-risk patients. Of the 51 survivors, 43 were correctly classified.

Although the Random Forest offered the best overall balance between evaluation metrics, missing 11 of 24 death events is a substantial limitation in a clinical screening setting.

## ROC-AUC and PR-AUC

ROC-AUC and precision-recall AUC were calculated using the probabilities generated by each model.

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Random Forest | 0.789 | 0.617 |
| Gaussian Naive Bayes | 0.781 | 0.538 |
| XGBoost | 0.739 | 0.528 |
| Tuned Decision Tree | 0.722 | 0.483 |
| Decision Tree | 0.654 | 0.425 |

The Random Forest achieved the highest ROC-AUC and PR-AUC among the evaluated models.

PR-AUC was particularly relevant because the positive class is both clinically important and moderately underrepresented.

However, these results are based on a small internal test set. They do not establish that the Random Forest would outperform the other models in different patient populations.

## Cross-Validation

Hyperparameter selection used five-fold cross-validation within the training set.

Given the small cohort, performance may vary considerably between individual folds. Mean scores should therefore be interpreted alongside their standard deviations.

The held-out test set was not used to fit model parameters. However, the subsequent exploratory threshold analysis used the test set. Threshold performance was therefore not independently validated.

## Exploratory Threshold Analysis

The default classification threshold was 0.50. Lower thresholds were examined to determine how changes in sensitivity affected the number of missed death events and false-positive alerts.

The Random Forest produced the following results:

| Threshold | Recall | Precision | False Negatives | False Positives |
|---:|---:|---:|---:|---:|
| 0.10 | 0.958 | 0.411 | 1 | 33 |
| 0.15 | 0.917 | 0.449 | 2 | 27 |
| 0.20 | 0.833 | 0.465 | 4 | 23 |
| 0.25 | 0.833 | 0.500 | 4 | 20 |
| 0.30 | 0.833 | 0.541 | 4 | 17 |
| 0.35 | 0.708 | 0.548 | 7 | 14 |
| 0.40 | 0.583 | 0.560 | 10 | 11 |
| 0.45 | 0.542 | 0.591 | 11 | 9 |
| 0.50 | 0.542 | 0.619 | 11 | 8 |
| 0.55 | 0.458 | 0.611 | 13 | 7 |

Lowering the threshold to 0.30 increased recall to 83.3% but generated 17 false-positive alerts. At a threshold of 0.35, the number of false positives decreased to 14, while recall dropped to 70.8%.

These results illustrate a practical clinical trade-off: detecting more high-risk patients increases the number of alerts that healthcare professionals need to assess.

The analysis did not identify or select an optimal threshold. Its purpose was to explore this trade-off using the available test data. The default threshold of 0.50 remains the primary basis for test-set evaluation.

Selecting a final classification threshold would require separate validation data and predefined clinical workflow requirements.

## Main Findings

A model that classified every patient as a survivor would already achieve approximately 68% accuracy. This illustrates why accuracy alone is insufficient for evaluating mortality prediction in this dataset.

Including the available baseline variables improved performance compared with models using only four continuous predictors.

At the default threshold, the Decision Tree achieved the highest recall but performed worse in terms of precision and accuracy. The Random Forest provided the most suitable preliminary overall balance and achieved the highest ROC-AUC and PR-AUC.

Lowering the Random Forest classification threshold improved mortality detection but also increased the number of false-positive alerts.

Removing follow-up duration substantially reduced model performance, demonstrating the importance of preventing target leakage when developing clinical prediction models.

None of the evaluated models achieved performance sufficient for clinical deployment.

## Validation Limitations

Model development and hyperparameter selection used cross-validation within the training set. Final model performance was evaluated on a held-out internal test set.

The project did not include external validation. The reported results therefore describe internal performance and do not establish generalizability to other hospitals or patient populations.

The test set contained only 75 patients, including 24 death events. With a sample of this size, individual classification errors can substantially affect the reported performance metrics.

## Outcome Limitation

The target variable records whether a patient died during follow-up. However, follow-up duration varied between 4 and 285 days. The models therefore do not predict mortality within a fixed time horizon, such as 30 or 90 days. Patients with longer follow-up periods also had more time in which the outcome could occur.

A time-to-event analysis would be more appropriate for accounting for differences in follow-up duration and censoring. Survival analysis was outside the scope of this classification project.

## Clinical Limitations

The project relies on a small retrospective dataset from a limited clinical setting. It does not define a fixed prediction horizon and includes neither external nor prospective validation.

The analysis did not compare the models with established clinical risk scores. It also did not assess whether using model predictions would improve clinical decisions or patient outcomes through a clinical utility or intervention study.

Threshold analysis was exploratory. Further validation would be necessary before selecting a threshold for a clinical workflow.

The models generate statistical estimates rather than treatment recommendations. Neither statistical associations nor feature importance establish causal relationships.

Performance may also differ across demographic groups, hospitals, and healthcare systems.

## Conclusion

This project examines how machine learning models can use baseline clinical data to classify mortality outcomes in patients with heart failure.

Among the evaluated models, the Random Forest offered the most suitable preliminary overall performance for the defined screening objective. At the default classification threshold, however, it identified only 13 of 24 death events and missed 11. Its current performance is insufficient for clinical use.

The threshold analysis illustrates how improving sensitivity can increase the burden of false-positive alerts. Both aspects matter when evaluating a potential clinical screening tool.

The results provide an educational proof of concept rather than evidence of clinical effectiveness. Larger datasets, a fixed prediction horizon, external validation, and prospective clinical evaluation would be necessary before considering real-world use.
