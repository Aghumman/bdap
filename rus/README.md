# Random Undersampling (RUS) for Fraud Detection

## What is my part of this project?

My part is to test Random Undersampling (RUS) on credit card
fraud datasets and compare the results with our team's baseline.

The baseline trains models without resampling the training data.
The RUS experiments will use fewer legitimate transactions during
training to investigate how this affects fraud detection.

## Why do we need this?

Fraud datasets usually contain far more legitimate transactions
than fraudulent ones. This is called class imbalance.

For example, if 99% of transactions are legitimate, a model could
predict "legitimate" for every transaction and achieve 99% accuracy.
However, it would miss every fraud case.

This is why accuracy alone is not enough for our project.

## What is RUS?

Random Undersampling randomly selects a smaller number of examples
from the majority class.

In our experiments, legitimate transactions are the majority class.
We keep the fraud examples in the training set and randomly select
a subset of the legitimate examples.

For example, suppose our training set contains:
- 10,000 legitimate transactions
- 100 fraudulent transactions

For a fraud-to-legitimate ratio of 1:3, we keep:
- 300 legitimate transactions
- 100 fraudulent transactions
- 400 transactions in total

RUS changes which examples we use for training. It does not delete
transactions from the original dataset.

## When do we apply RUS?

We split the data into training and test sets first.

RUS is applied only to the training data. The test set keeps its
original class distribution so we can evaluate the model on
transactions it has not learned from.

When using cross-validation, RUS must happen inside each training
fold. The validation fold must remain unchanged.

## What are the trade-offs?

Training on fewer transactions can reduce training time and may
help the model detect more fraud.

However, RUS can discard useful legitimate examples and may
increase false alarms. Better performance is not guaranteed;
we need to measure the results.

## Current status

- Created my RUS branch from the baseline branch.
- Started documenting the approach.
- No RUS experiments have been run yet.

## Which datasets will we use?

We plan to use the two datasets already included in our team's
baseline workflow:

1. ULB Credit Card Fraud Detection
   - The data file is creditcard.csv.
   - The target column is Class: 0 means legitimate and 1 means fraud.
   - We will start with this dataset.

2. IEEE-CIS Fraud Detection
   - The training files are train_transaction.csv and train_identity.csv.
   - The target column is isFraud.
   - We will work on this after completing the ULB experiment.

The datasets are downloaded separately.

## What are we comparing?

We want to answer:

How does randomly reducing legitimate training examples affect
fraud detection compared with training without resampling?

For a fair comparison, baseline and RUS experiments should use:
- The same dataset rows and train/test split.
- The same input features and preprocessing approach.
- The same model types and a consistent tuning procedure.
- The same evaluation metrics and decision threshold.

The main change is whether we undersample the training data.

## What do the sampling ratios mean?

Throughout this document, ratios mean fraud:legitimate.

For example, with 100 fraud examples in the training set:

| Ratio | Fraud kept | Legitimate kept | Total |
|-------|------------|-----------------|-------|
| 1:1   | 100        | 100             | 200   |
| 1:3   | 100        | 300             | 400   |
| 1:9   | 100        | 900             | 1,000 |

These are initial candidate ratios. We will confirm the final
settings against the selected paper before running experiments.

A ratio is only possible if enough legitimate examples are
available. RUS removes examples; it does not create new ones.

## How will we evaluate the models?

- Precision: Of the transactions flagged as fraud, how many
  were actually fraudulent?
- Recall: Of all actual fraud transactions, how many did we catch?
- F1 score: A measure that combines precision and recall.
- Average precision (AP): Summarizes the precision-recall trade-off
  across decision thresholds.
- Confusion matrix: Shows correct predictions, missed fraud,
  and legitimate transactions incorrectly flagged as fraud.
- Training time: Helps us compare the computational cost.

We will report AP by its exact name because it is not identical
to every method of calculating the area under a precision-recall curve.

## Planned steps

1. Set up the Python environment.
2. Download and inspect the ULB dataset.
3. Run the existing baseline and record its settings and results.
4. Add RUS to the training workflow.
5. Compare the candidate sampling ratios.
6. Repeat sampling with different random seeds to check stability.
7. Extend the experiment to IEEE-CIS.
8. Document the results and limitations.

## Reproduction scope

Comparing RUS with our team's baseline does not automatically
reproduce a paper's experiment.

Before claiming reproduction, we need to identify the exact
paper experiment and match its relevant settings. Any differences,
including additional datasets, will be documented.