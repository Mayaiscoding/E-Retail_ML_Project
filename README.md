# Customer Churn, Future Spend and Segmentation on Online Retail Data

This project uses two years of transactions from a UK-based online gift retailer to answer three questions:

1. **Churn (classification):** will a customer place no order in the next 6 months?
2. **Future spend (regression):** how much will a customer spend (£) in the next 6 months?
3. **Segmentation (clustering):** what kinds of customers does the business have?

The full analysis is in [`Final_Project.ipynb`](Final_Project.ipynb).

## Dataset

[Online Retail II](https://www.kaggle.com/datasets/jillwang87/online-retail-ii/data) (from the UCI Machine Learning Repository), covering 01/12/2009 to 09/12/2011. It has 1,067,371 transaction rows with invoice number, stock code, description, quantity, date, unit price, customer ID and country. Many of the customers are wholesalers.

## Data cleaning

- Removed rows with no customer ID, and duplicate rows
- Removed invoices containing letters (such as cancellations, marked `C`)
- Removed rows with a unit price of zero or less
- Removed stock codes that don't start with 5 digits (non-product entries)
- Added `TotalPrice` and aggregated the line items into one row per order

## Exploratory analysis

- Revenue peaks around the Christmas season.
- Of 5,852 customers, 4,234 ordered more than once and 1,618 ordered only once.
- 23.1% of customers generate 80% of revenue (Gini coefficient 0.741).

## Method

### Time-based snapshots

A random train/test split would let the models learn from the future. Instead, features are built only from orders before a cutoff date, and targets are measured over the following 6 months.

| Snapshot | Cutoff date | Customers | Churn rate | Role |
|---|---|---|---|---|
| A | 2010-06-09 | 2,760 | 28.6% | Train |
| B | 2010-12-09 | 4,282 | 53.4% | Train |
| C | 2011-06-09 | 4,941 | 47.9% | Test |

### Features (15)

- **RFM:** recency, frequency, monetary value, average order value
- **Trend:** revenue and orders in the last 90 days compared with the 90 days before
- **Rhythm:** tenure, average gap between orders, how overdue the customer is, single-order flag

### Tuning

Models were tuned with randomized search (20 iterations) and 5-fold cross-validation grouped by customer, so the same customer never appears in both the training and validation folds. Churn models were tuned on ROC-AUC and regression models on RMSE.

## Results

### Churn prediction (test snapshot)

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| **LightGBM** | **0.804** | 0.745 | 0.650 | 0.873 |
| XGBoost | 0.801 | 0.743 | 0.646 | 0.875 |
| Random Forest | 0.801 | 0.741 | 0.653 | 0.857 |
| Naive Bayes | 0.801 | 0.742 | 0.653 | 0.860 |
| SVC | 0.800 | 0.505 | 0.799 | 0.369 |
| MLP (neural network) | 0.799 | 0.745 | 0.635 | 0.902 |
| Logistic Regression | 0.798 | 0.738 | 0.659 | 0.838 |
| Baseline: RFM Logistic | 0.796 | 0.699 | 0.701 | 0.697 |
| Decision Tree | 0.789 | 0.728 | 0.595 | 0.939 |
| KNN | 0.788 | 0.731 | 0.637 | 0.857 |

LightGBM had the highest test ROC-AUC, but the models are close: it is less than 0.01 above the simple RFM baseline. The neural network did not improve on it.

### Future spend prediction (test snapshot)

| Model | MAE (£) | RMSE (£) | R² |
|---|---|---|---|
| **Random Forest** | 678 | **3,455** | **0.538** |
| KNN | **635** | 3,475 | 0.533 |
| XGBoost | 654 | 3,542 | 0.515 |
| LightGBM | 724 | 3,609 | 0.496 |
| Baseline: CLV formula | 895 | 3,749 | 0.456 |
| Decision Tree | 704 | 3,886 | 0.416 |
| SVR | 709 | 3,996 | 0.382 |
| Ridge | 877 | 4,409 | 0.248 |
| Lasso | 873 | 4,412 | 0.247 |

Random Forest, KNN, XGBoost and LightGBM perform similarly. All models struggle with customers who churn, often predicting some spend for people who spent nothing, and R² on the log scale is negative for every model.

### Customer segments (K-Means on RFM, K = 4)

| Segment | Share | Median recency (days) | Median orders | Median spend (£) | Churn rate | Suggested action |
|---|---|---|---|---|---|---|
| Champions | 16% | 22 | 13 | 4,870 | 7% | Retain |
| Recent growing customers | 14% | 21 | 3 | 840 | 31% | Upsell |
| Fading regulars | 30% | 183 | 4 | 1,285 | 44% | Reactivate |
| Lapsed one-time buyers | 40% | 245 | 1 | 280 | 73% | Low-cost win-back |

Champions account for about 70% of the revenue in the following 6 months. The clusters were also visualized with PCA, t-SNE and 3D plots.

## How to run

1. Clone this repository.
2. Install the requirements (NumPy 2.0+ and pandas 2.2+ are needed):

   ```bash
   pip install jupyter "numpy>=2.0" "pandas>=2.2" matplotlib seaborn scipy scikit-learn xgboost lightgbm plotly
   ```

3. Download the dataset from Kaggle and place `online_retail_09_10.csv` and `online_retail_10_11.csv` in the same folder as the notebook.
4. Run `jupyter notebook Final_Project.ipynb`.

## Limitations

- The models are tested on a single 6-month period, so small differences between them may not hold in other periods.
- Churn rates differ considerably between snapshots, which may reflect seasonality.
