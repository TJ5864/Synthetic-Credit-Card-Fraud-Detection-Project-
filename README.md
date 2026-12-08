# Credit Card Fraud Detection
### Senior Data Science Final Project

This project explores how different machine learning and deep learning approaches detect fraudulent credit card transactions using IBM’s synthetic transaction dataset.

After graduation, I will begin working full-time as a Data Scientist at Valley Bank. I wanted to use my senior Data Science final project to gain experience with a banking-related problem while practicing different tools for data analysis, fraud detection, and model evaluation.

## Project Goals

- Explore differences between legitimate and fraudulent transactions.
- Prepare categorical and numerical data for machine learning.
- Compare logistic regression, decision trees, K-means clustering, and neural networks.
- Investigate class imbalance, classification thresholds, and class-weighted training.
- Understand the tradeoff between catching fraud and generating false alarms.

## Dataset

The project uses the synthetic credit card transaction dataset released with [IBM TabFormer](https://github.com/IBM/TabFormer).

The full dataset contains approximately 24 million transactions. It includes transaction amounts, payment methods, merchant categories, timestamps, customer/card identifiers, and fraud labels. These are simulated transactions designed to resemble purchasing behavior, rather than actual customer transaction records.

For the main supervised-learning experiments, I created a reproducible random sample containing:

| Class | Transactions |
|---|---:|
| Legitimate | 486,847 |
| Fraudulent | 600 |
| **Total** | **487,447** |

The sample was divided into stratified training, validation, and test sets using `random_state=42`:

| Split | Transactions | Fraud cases |
|---|---:|---:|
| Training | 292,468 | 360 |
| Validation | 97,489 | 120 |
| Testing | 97,490 | 120 |

Early exploratory experiments used a smaller preview of 10,000 transactions containing 15 fraud cases.

### Downloading the Data

The full dataset is excluded from this repository because of its size.

1. Visit the [IBM dataset directory](https://github.com/IBM/TabFormer/tree/main/data/credit_card).
2. Download and extract the transaction archive using the links provided there.
3. Place `card_transaction.v1.csv` in the same folder as the notebooks.
4. Run the data-loading and sampling cells before running the modeling cells.

The notebooks expect the filename:

```text
card_transaction.v1.csv
```

The main sample was created by reading the CSV in chunks of 100,000 rows and retaining each row with a probability of 0.02 using `np.random.default_rng(42)`. Reproducing the exact sample requires the same source file, row order, and sampling procedure.

## Methods

### Exploratory Data Analysis

I examined class imbalance and compared transaction amounts, payment methods, and time-of-day patterns between legitimate and fraudulent transactions.

### Logistic Regression

Experiments included forward feature selection on the initial preview, regularization strength, class weighting, expanded feature sets, and decision thresholds.

### Decision Trees

I tested decision trees with different depths to investigate whether nonlinear rules and feature interactions improved detection.

### K-Means Clustering

I explored different numbers of clusters and distance-based anomaly scores to investigate whether fraud appeared in distinct or unusual transaction groups. Fraud labels were used afterward to inspect the clusters, rather than as clustering inputs.

### Neural Networks

I built feedforward neural networks in PyTorch and compared unweighted training with a loss function that gave fraudulent examples ten times the weight of legitimate examples.

## Evaluation

Because fraud is rare, a model can achieve high accuracy while missing almost every fraud case. The analysis therefore emphasizes:

- **Precision:** How many flagged transactions are actually fraudulent?
- **Recall:** How many actual fraud cases are detected?
- **Average precision:** How well does the model rank fraud across classification thresholds?
- **False positives:** Legitimate transactions incorrectly flagged.
- **False negatives:** Fraudulent transactions missed.

Validation data is used to compare settings and thresholds. Reported validation results should not be interpreted as final held-out test performance.

## Repository Contents

| File | Description |
|---|---|
| `LogisticRegression.ipynb` | Logistic regression experiments and decision tree comparison |
| `decision_tree.ipynb` | Separate decision tree development notebook |
| `Kmean.ipynb` | Clustering and anomaly-detection exploration |
| `NNetwork.ipynb` | PyTorch neural network experiments |

Some notebooks contain exploratory cells and require earlier preparation cells to be run first.

## Tools

- Python
- pandas and NumPy
- scikit-learn
- PyTorch
- Matplotlib
- Jupyter notebooks
- Git and GitHub

### Setup

Create a Python environment and install the main dependencies:

```bash
pip install pandas numpy scipy scikit-learn torch matplotlib jupyter
```

Open the notebooks in Jupyter or VS Code with a Python/Jupyter environment selected. For the large CSV, use the chunked loading cells rather than opening the entire file in a spreadsheet.

## Findings and Limitations

The experiments illustrate that increasing fraud recall often increases false alarms. Neither additional model complexity nor class weighting automatically improved validation performance.

Important limitations include:

- The data is synthetic, so results do not establish effectiveness on real bank transactions.
- Early clustering and feature-selection experiments contained only 15 fraud cases.
- Random transaction splits can place transactions from the same customer in multiple sets.
- Feature sets differed across some experiments, limiting direct comparisons between architectures.
- User and card identifiers may encourage customer-specific memorization.
- Transaction error fields may not be available at every real-world prediction stage.
- Neural network results may vary with initialization and batch order.

This is an educational research project, not a production fraud detection system. It is not affiliated with or endorsed by Valley Bank.

## References and Acknowledgments

- [IBM TabFormer repository and dataset](https://github.com/IBM/TabFormer)
- Altman, E. R. (2019). [Synthesizing Credit Card Transactions](https://arxiv.org/abs/1910.03033).
- Padhi, I., et al. (2021). [Tabular Transformers for Modeling Multivariate Time Series](https://arxiv.org/abs/2011.01843).

OpenAI Codex was used for brainstorming, explanations, debugging assistance, and editing project documentation.
