# Insurance Claims Analysis

An exploratory data analysis and machine learning project investigating automobile insurance claim frequency across 50,000 policy records.

Developed as part of a McMaster University and Co-operators insurance analytics workshop.

## Objective

Investigate whether customer, vehicle and policy characteristics can be used to predict the number of insurance claims associated with a policy.

## Technologies

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- imbalanced-learn
- Jupyter Notebook

## Dataset

The dataset contains 50,000 automobile insurance policy records with variables including:

- Annual mileage
- Annual income
- Credit band
- Vehicle value and model
- Geographic location
- Occupation
- Vehicle ownership
- Winter tire usage

The target variable is `claimcount`, representing the number of claims associated with each policy.

## Methodology

### Data Preparation

- Explored relationships between numerical variables.
- Encoded categorical and ordinal features.
- Investigated multicollinearity using variance inflation factors.
- Split the dataset into training and testing sets.

### Machine Learning

Evaluated classification models using cross-validation and investigated the effects of severe class imbalance.

Applied SMOTE to the training dataset to generate synthetic minority-class observations before training a Random Forest classifier.

### Model Evaluation

Evaluated predictive performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Majority-class baseline comparison

## Results

### Claim Distribution

| Claims | Policies | Percentage |
|---|---:|---:|
| 0 | 49,354 | 98.708% |
| 1 | 638 | 1.276% |
| 2 | 8 | 0.016% |
| Total | 50,000 | 100% |

### Test Performance

| Metric | Random Forest + SMOTE | Majority Baseline |
|---|---:|---:|
| Accuracy | 98.71% | 98.71% |
| Balanced accuracy | 33.33% | 33.33% |
| Macro F1-score | 0.3312 | 0.3312 |
| Recall for non-zero claims | 0% | 0% |

## Key Findings

Despite achieving 98.71% accuracy, the Random Forest classifier predicted zero claims for every observation in the test dataset.

The model performed identically to a baseline classifier that always predicted the most frequent outcome.

This illustrates several challenges in insurance analytics:

- Accuracy can be misleading when dealing with highly imbalanced datasets.
- Synthetic oversampling does not guarantee improved minority-class detection.
- Extremely rare outcomes can limit a model's ability to learn meaningful patterns.
- Baseline comparisons are essential when evaluating predictive performance.

## Future Improvements

- Explore Poisson and negative binomial regression.
- Investigate zero-inflated statistical models.
- Evaluate binary claim occurrence separately from claim frequency.
- Experiment with cost-sensitive learning.
- Explore additional feature engineering and alternative evaluation metrics.

## Repository Structure

| File | Description |
|---|---|
| [workshop_v3.ipynb](workshop_v3.ipynb) | Main analysis and modelling notebook |
| [workshop_v2.py](workshop_v2.py) | Earlier modelling iteration |
| [workshop.py](workshop.py) | Initial implementation |

## Data Availability

The original workshop dataset is not included in this repository. The notebook contains saved analysis outputs and visualizations for review.
