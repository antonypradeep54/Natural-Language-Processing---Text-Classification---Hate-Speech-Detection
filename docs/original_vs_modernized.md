# Human-Led, AI-Assisted Development

*Revisiting My Five-Year-Old NLP Project*

## 1. Purpose of Modernization

This project revisits an earlier academic NLP solution for classifying Twitter content as hate speech or non-hate speech. The objective is to improve data quality, evaluation methodology, maintainability and practical usability through human-led, AI-assisted development, while retaining Logistic Regression as the core algorithm.

Both notebooks are preserved as historical records:

- [Original notebook](../notebooks/hate_speech_detection_original.ipynb)
- [Modernized notebook](../notebooks/hate_speech_detection_modernized.ipynb)

This comparison is based on source code and saved execution outputs, not an independent rerun. The modernized notebook was successfully executed in Colab by the project author.

## 2. Executive Summary

| Area | Original | Modernized |
| --- | --- | --- |
| Focus | Academic classification exercise | Business-oriented experimental AI workflow |
| Data preparation | Exploratory text processing | Validated, normalized and deduplicated model inputs |
| Feature extraction | TF-IDF unigrams | TF-IDF unigrams and bigrams |
| Algorithm | Logistic Regression | Logistic Regression retained |
| Imbalance | Class weighting | Class weighting and threshold analysis |
| Evaluation | Training-set metrics and contaminated final test evaluation | Separate model training and test evaluation; exploratory threshold selection |
| Inference | No custom-input workflow | Interactive classification with probability output |
| Limitations | No dedicated section | Explicit limitations and future enhancements |

The principal achievement is improved methodological rigor, not a demonstrated increase in predictive performance over the original project.

## 3. Data Preparation and Quality

The modernized workflow checks missing values, identifiers, labels, empty processed text and duplicate processed tweets. Assertions verify essential final dataset conditions.

| Cleaning stage | Records removed | Remaining records |
| --- | ---: | ---: |
| Initial dataset | — | 31,962 |
| Empty processed tweets | 31 | 31,931 |
| Conflicting-label records | 9 | 31,922 |
| Redundant consistent-label records | 3,638 | 28,284 |
| Total | 3,678 | 28,284 |

Overall, 11.51% of records were removed. No exact duplicate processed tweets remained. This reduces the risk of identical normalized inputs crossing the train-test boundary, but does not eliminate near-duplicate or semantic overlap.

| Final class | Count | Share |
| --- | ---: | ---: |
| Non-hate speech (0) | 26,438 | 93.47% |
| Hate speech (1) | 1,846 | 6.53% |

The dataset remains severely imbalanced. Removing conflicting labels and duplicates also changes the evaluation population; the effect on representativeness requires further study.

## 4. NLP and Text Preprocessing

| Area | Original | Modernized |
| --- | --- | --- |
| Tokenization | TweetTokenizer | TweetTokenizer retained |
| Encoding | Specific string replacements | `ftfy` and Unicode NFKC normalization |
| User mentions | Symbol-level processing | Complete mention removal |
| URLs | No dedicated removal in model pipeline | Explicit URL removal |
| Stopwords | Exploratory processing | Integrated into normalized model inputs |
| Negation | No explicit preservation policy | Selected negations retained |
| Hashtags | Exploratory processing | Extracted and retained in normalization |
| Model input | Raw tweet column | Normalized `processed_tweet` column |

The original notebook defines `X = Twitter_Data.tweet`, so its exploratory preprocessing is not fully connected to the model input. The modernized notebook uses `X = df["processed_tweet"]` and reuses `normalize_text()` for inference. This improves consistency between training and inference.

## 5. Machine Learning Methodology

| Parameter | Original | Modernized |
| --- | --- | --- |
| Train-test ratio | 75:25 | 80:20 |
| Stratification | Not specified | `stratify=y` |
| Training records | 23,971 | 22,627 |
| Test records | 7,991 | 5,657 |
| TF-IDF vocabulary cap | Not configured in code | 10,000 |
| N-grams | Unigrams | Unigrams and bigrams |
| Minimum document frequency | Default | 2 |
| Sublinear term frequency | Default (off) | Enabled |
| Feature representation | Dense conversion for inspection | Sparse representation retained |
| Class weighting | Balanced Logistic Regression | Baseline and class-weighted Logistic Regression |
| Hyperparameter search | GridSearchCV | Not performed |
| Threshold analysis | Not performed | 0.10–0.90 in 0.10 increments |

Both initial TF-IDF workflows fit the vectorizer on training data and transform test data. The modernized feature matrices are 99.93% sparse. The modernized test set contains 5,288 negative and 369 positive examples.

## 6. Data Leakage — Critical Findings

In Section 15 of the original notebook, the final estimator is fitted and evaluated on the same test data:

```python
logreg_be_cv.fit(X_test_tfidf_dtm, y_test)
be_cv_y_pred_class_test = logreg_be_cv.predict(X_test_tfidf_dtm)
```

The saved results report macro recall of 98.70%, macro F1 of 92.20%, one false negative and 180 false positives. These are not valid estimates of generalization to unseen data.

Section 13 also uses ordinary `KFold`, predicts on training folds, reuses a previously fitted vectorizer across folds, and does not explicitly set recall as the grid-search scoring metric. These choices weaken the intended cross-validation methodology.

The modernized notebook trains models on the training partition and evaluates on the test partition. It corrects the direct test-set fitting problem. However, it also uses the test partition to explore and select thresholds. An independent evaluation set is still required to obtain an unbiased estimate of the selected configuration's performance.

## 7. Model Performance Evaluation

The following figures are from saved executable outputs in modernized Sections 13.3–13.5. Precision, recall and F1 refer to the positive (hate speech) class.

| Metric | Baseline 0.50 | Weighted 0.50 | Baseline 0.20 | Weighted 0.70 |
| --- | ---: | ---: | ---: | ---: |
| Accuracy (%) | 94.87 | 92.89 | 95.56 | 95.44 |
| Precision (%) | 89.90 | 47.04 | 71.53 | 68.69 |
| Recall (%) | 24.12 | 71.00 | 53.12 | 55.28 |
| F1 (%) | 38.03 | 56.59 | 60.96 | 61.26 |
| Specificity (%) | 99.81 | 94.42 | 98.52 | 98.24 |
| Balanced accuracy (%) | 61.97 | 82.71 | 75.82 | 76.76 |
| True positives | 89 | 262 | 196 | 204 |
| False positives | 10 | 295 | 78 | 93 |
| True negatives | 5,278 | 4,993 | 5,210 | 5,195 |
| False negatives | 280 | 107 | 173 | 165 |

Average Precision is 64.62% for the baseline and 63.59% for the weighted model, compared with a positive-class prevalence reference of 6.52%. Average Precision is calculated across thresholds, not at a single operating threshold.

### Threshold trade-offs

Moving the baseline threshold from 0.50 to 0.20 increases positive-class F1 by 22.93 percentage points and recall by 29.00 percentage points, while reducing false negatives from 280 to 173 (38.21%). False positives increase from 10 to 78. No model retraining is required for this adjustment.

The notebook retains baseline Logistic Regression at 0.20 as its candidate for independent validation. The weighted model at 0.70 actually has the highest observed F1 among the evaluated thresholds (61.26% versus 60.96%). The baseline candidate has higher precision, fewer false positives and slightly higher Average Precision, while the weighted alternative detects eight additional positive examples at the cost of 15 additional false positives. Neither is established as optimal for a real moderation workflow.

An always-negative classifier would achieve 93.48% accuracy on this test set while detecting no hate speech. Accuracy alone is therefore inadequate.

The original macro-averaged results and modernized positive-class metrics are not directly comparable. Different preprocessing, partitions and evaluation methods prevent a valid before-and-after predictive performance claim.

## 8. Engineering and Product Management Maturity

| Capability | Modernization outcome |
| --- | --- |
| Business framing | Explicit content moderation problem and intended value |
| Data quality | Validation checks and assertions |
| Maintainability | Reusable normalization and metric functions |
| Decision-making | Explicit precision–recall and threshold trade-offs |
| Inference | Custom text input and labeled test examples |
| Transparency | Documented limitations and future enhancements |
| Delivery | Successful Colab execution and preservation of both versions |

A moderation product must balance missed harmful content against incorrect flags on legitimate speech. The threshold is a product decision informed by policy, review capacity and the relative cost of errors, not merely a technical parameter. Human review is recommended rather than automatic enforcement based on this prototype.

## 9. Human-Led, AI-Assisted Development

The modernization used Generative AI as a development collaborator, with the project author directing the work, reviewing recommendations, evaluating results and determining scope. The original notebook predates this modernization exercise.

The workflow illustrates the distinction between generating code and accepting responsibility for an AI solution. Human judgment remains necessary to identify evaluation flaws, interpret imbalanced classification metrics, assess trade-offs and decide when an experimental project is ready to document and share.

The modernization demonstrates how human expertise, critical thinking and decision-making can be complemented by Generative AI capabilities to improve an existing machine learning solution.

## 10. Known Limitations and Future Enhancements

### Documentation reconciliation

The frozen modernized notebook contains manually written metrics that differ from its saved executable outputs. This document uses the latter as the reference for the reviewed run.

| Candidate metric | Notebook Section 15 narrative | Saved output |
| --- | ---: | ---: |
| Accuracy (%) | 95.65 | 95.56 |
| Precision (%) | 72.69 | 71.53 |
| Recall (%) | 53.39 | 53.12 |
| F1 (%) | 61.56 | 60.96 |
| Specificity (%) | 98.60 | 98.52 |
| Balanced accuracy (%) | 75.99 | 75.82 |
| Average Precision (%) | 64.82 | 64.62 |

Section 13.6's claim that the baseline candidate has the highest observed F1 is superseded by the saved threshold table. The notebooks are intentionally preserved unchanged; this document records the discrepancy rather than concealing it.

### Remaining limitations

- Threshold selection uses the test data; reported candidate metrics are exploratory.
- TF-IDF and Logistic Regression have limited contextual and semantic understanding. Saved inference examples include missed positive cases.
- Dataset imbalance, label quality and demographic or linguistic representativeness require further assessment.
- Probability calibration, statistical significance and subgroup fairness have not been established.
- Colab setup references a feature branch, requires manual dataset upload and custom input, and randomly samples inference examples without a fixed seed.
- The prototype is educational and experimental, not production-ready automated moderation.

### Future enhancements (outside current scope)

- Establish an independent validation and final test protocol; perform tuning within training/validation data.
- Compare contextual models such as BERT against a reproducible baseline.
- Improve data diversity and assess subgroup performance and labeling quality.
- Evaluate probability calibration, moderation costs and human review workflows.
- Pin dependencies and dataset versions, automate reproducibility checks and synchronize generated metrics with narrative documentation.

## 11. Conclusion

Revisiting this project demonstrates how an existing machine learning solution can be modernized through human-led, AI-assisted development without replacing its core algorithm. The principal outcomes are stronger data preparation, correction of direct test-set training, clearer evaluation trade-offs and a more transparent experimental workflow.

The modernization is complete within its agreed educational scope. Further improvements remain possible, but are intentionally deferred. The project demonstrates the importance of combining AI-assisted implementation with human accountability, evidence-based decisions and disciplined delivery.
