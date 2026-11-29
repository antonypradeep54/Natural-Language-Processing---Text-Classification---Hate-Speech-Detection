# Human-Led, AI-Assisted Development

### Revisiting My Five-Year-Old NLP Project

**Natural Language Processing | Text Classification | Hate Speech Detection**

## 1. Project Overview

Five years ago, I developed a Natural Language Processing (NLP) solution to classify social media content as hate speech or non-hate speech.

With the evolution of Generative AI, I decided to revisit and modernize this project through a human-led, AI-assisted development approach.

Rather than simply replacing the existing machine learning algorithm with a more advanced model, the objective was to critically evaluate the original implementation, identify opportunities for improvement and transform an academic machine learning exercise into a more structured, business-oriented AI solution.

Both the original and modernized implementations have been preserved in this repository.

## 2. Business Problem

The increasing volume of user-generated content on social media platforms makes manual content moderation challenging.

An AI-assisted hate speech detection solution can help content moderation teams identify potentially harmful content, prioritize cases for human review and support a safer digital environment.

However, the solution must balance two important risks:

- **False Negatives:** Harmful content that remains undetected.
- **False Positives:** Legitimate content that is incorrectly classified as hate speech.

Balancing these risks requires both technical evaluation and product management judgment.

## 3. Project Objectives

- Revisit and critically evaluate the original NLP implementation.
- Improve data quality and text preprocessing.
- Identify and address data leakage.
- Evaluate model performance on an imbalanced dataset.
- Explore class weighting and classification threshold optimization.
- Introduce an interactive prediction capability.
- Demonstrate human-led, AI-assisted development.
- Document technical decisions, limitations and future enhancement opportunities.

## 4. Dataset Overview

The dataset consists of labeled tweets classified into two categories:

| Class | Classification |
|---|---|
| 0 | Non-Hate Speech |
| 1 | Hate Speech |

### Data Quality Improvements

| Parameter | Records |
|---|---:|
| Original dataset | 31,962 |
| Empty processed tweets removed | 31 |
| Conflicting-label records removed | 9 |
| Redundant records removed | 3,638 |
| Total records removed | 3,678 |
| Final dataset | 28,284 |

Approximately **11.51% of the original dataset** was removed through data quality and cleaning activities.

### Final Class Distribution

| Classification | Records | Percentage |
|---|---:|---:|
| Non-Hate Speech | 26,438 | 93.47% |
| Hate Speech | 1,846 | 6.53% |
| **Total** | **28,284** | **100%** |

The significant class imbalance makes accuracy alone an insufficient measure of model performance.

## 5. Solution Workflow

The modernized solution follows a structured machine learning workflow:

1. Dataset loading and validation
2. Exploratory data analysis
3. Text normalization and preprocessing
4. Duplicate and conflicting-label removal
5. Stratified train-test split
6. TF-IDF feature extraction
7. Baseline Logistic Regression
8. Class-Weighted Logistic Regression
9. Model performance evaluation
10. Classification threshold analysis
11. Candidate model selection
12. Interactive prediction and inference

## 6. Original vs. Modernized Implementation

| Capability | Original | Modernized |
|---|---|---|
| Development approach | Academic ML exercise | Human-led, AI-assisted development |
| Business problem definition | Limited | Explicitly defined |
| Data quality validation | Limited | Structured validation |
| Duplicate handling | Limited | Systematic removal |
| Text preprocessing | Exploratory | Integrated into model inputs |
| Feature extraction | TF-IDF unigrams | TF-IDF unigrams and bigrams |
| Train-test split | 75:25 | Stratified 80:20 |
| Core algorithm | Logistic Regression | Logistic Regression |
| Class imbalance handling | Class weighting | Baseline and class-weighted models |
| Classification threshold analysis | Not performed | Implemented |
| Direct test-set training | Identified | Corrected |
| Interactive prediction | Not implemented | Implemented |
| Limitations | Limited documentation | Explicitly documented |

The modernization deliberately retains Logistic Regression as the core machine learning algorithm.

The objective is to demonstrate that improving an AI solution does not always require replacing its underlying model.

For a detailed technical comparison, refer to:

[Original vs. Modernized – Detailed Comparison](docs/original_vs_modernized.md)

## 7. Model Performance

Two Logistic Regression configurations were evaluated:

- Baseline Logistic Regression
- Class-Weighted Logistic Regression

Classification thresholds ranging from 0.10 to 0.90 were explored to understand the trade-offs between precision, recall and F1 Score.

### Candidate Model

**Baseline Logistic Regression — Classification Threshold: 0.20**

| Evaluation Metric | Default Threshold (0.50) | Candidate Threshold (0.20) |
|---|---:|---:|
| Accuracy | 94.87% | 95.56% |
| Precision | 89.90% | 71.53% |
| Recall | 24.12% | 53.12% |
| F1 Score | 38.03% | 60.96% |
| False Negatives | 280 | 173 |
| False Positives | 10 | 78 |

### Key Outcomes

- F1 Score increased by **22.93 percentage points**.
- Recall increased by **29.00 percentage points**.
- False negatives decreased by **38.21%**.
- These changes were achieved without retraining the baseline model.

The improved detection of hate speech comes at the cost of lower precision and additional false positives.

The class-weighted model at a threshold of 0.70 achieved a slightly higher observed F1 Score of 61.26%. However, the baseline candidate provides higher precision and fewer false positives.

The selected configuration is a candidate for further independent validation, rather than a production-ready model.

**Evaluation Note:** These improvements represent a comparison between classification thresholds of the modernized baseline model. They do not establish a predictive performance improvement over the original five-year-old implementation.

## 8. Human-Led, AI-Assisted Development

Generative AI was leveraged as a development collaborator throughout the modernization journey.

### Human Responsibilities

- Define the project objectives and scope.
- Establish the business context.
- Critically evaluate technical recommendations.
- Review and validate generated code.
- Execute and interpret model results.
- Evaluate technical and business trade-offs.
- Make decisions on model selection and project completion.

### Generative AI Assistance

- Review the existing implementation.
- Identify potential technical improvements.
- Assist with code modernization.
- Recommend alternative evaluation approaches.
- Support troubleshooting and analysis.
- Assist with technical documentation.

The modernization demonstrates how human expertise, critical thinking and decision-making can be complemented by Generative AI capabilities to improve an existing machine learning solution.

Generative AI serves as a development collaborator, while human judgment remains central to decision-making and accountability.

## 9. AI Product Management Perspective

Developing an AI solution involves more than training a machine learning model.

This project demonstrates several principles relevant to AI Product Management:

| Product Management Capability | Application in This Project |
|---|---|
| Problem Definition | Identify the content moderation challenge |
| Business Value | Support efficient identification of harmful content |
| Data Quality | Establish reliable model inputs |
| Success Metrics | Evaluate precision, recall and F1 Score |
| Risk Management | Understand false-positive and false-negative risks |
| Evidence-Based Decisions | Evaluate model and threshold alternatives |
| Responsible AI | Recognize limitations and retain human oversight |
| Scope Management | Complete the agreed modernization scope while documenting future enhancements |

The selection of a classification threshold is not merely a technical decision. It must also consider moderation policies, the cost of classification errors and the capacity of human review teams.

## 10. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development and execution environment |
| Pandas | Data preparation and analysis |
| NumPy | Numerical computation |
| NLTK | Natural Language Processing |
| ftfy | Text encoding correction |
| Scikit-learn | Feature extraction, model training and evaluation |
| Matplotlib | Data visualization |
| Logistic Regression | Binary text classification |
| TF-IDF | Text feature representation |
| Generative AI | Development and documentation assistance |
| GitHub | Version control and project documentation |

## 11. Repository Structure

```
Natural-Language-Processing---Text-Classification---Hate-Speech-Detection/
│
├── notebooks/
│   ├── hate_speech_detection_original.ipynb
│   └── hate_speech_detection_modernized.ipynb
│
├── docs/
│   └── original_vs_modernized.md
│
└── README.md
```

### Project Resources

- [Original NLP Notebook](notebooks/hate_speech_detection_original.ipynb)
- [Modernized NLP Notebook](notebooks/hate_speech_detection_modernized.ipynb)
- [Detailed Technical Comparison](docs/original_vs_modernized.md)

### Running the Modernized Notebook

1. Open the modernized notebook in Google Colab.
2. Execute the environment setup and library import sections.
3. Upload the required dataset when prompted.
4. Execute the notebook sections sequentially.
5. Review the model evaluation results.
6. Enter custom text in the interactive prediction section.

## 12. Known Limitations

- Classification threshold selection was performed using the test dataset. Independent validation is required.
- TF-IDF and Logistic Regression have limited contextual and semantic understanding.
- Dataset imbalance and labeling quality may influence model performance.
- Model fairness across demographic and linguistic groups has not been established.
- Probability calibration requires further evaluation.
- Some manually documented metrics in the frozen notebook differ from its saved execution outputs. These discrepancies are recorded in the detailed comparison document.
- The solution is an experimental prototype and is not intended for autonomous production content moderation.

## 13. Future Enhancements

- Introduce independent validation and final test datasets.
- Explore contextual language models such as BERT.
- Improve dataset diversity and representativeness.
- Evaluate model fairness and probability calibration.
- Introduce a human-in-the-loop content moderation workflow.
- Develop an application for interactive content moderation.
- Improve experiment reproducibility and automated documentation.

These enhancements are outside the current modernization scope.

## 14. Conclusion

Revisiting this five-year-old NLP project provided an opportunity to evaluate an existing machine learning solution from both technical and product management perspectives.

The modernization demonstrates that meaningful improvements can be achieved through better data quality, stronger evaluation methodology, informed decision-making and effective collaboration with Generative AI, even while retaining the original core machine learning algorithm.

The project reinforces an important principle:

**Generative AI can accelerate development, but human expertise, critical thinking and accountability remain essential to building meaningful AI solutions.**
