# Diamond Price Prediction

My first machine learning project: predicting the price of a diamond from its physical properties using Python and scikit-learn.

## Problem
Given a diamond's carat, cut, color, clarity, depth, table and size (x, y, z), predict its **price in USD**.

- **Type:** supervised learning
- **Task:** regression (price is a continuous number)
- **Target variable:** `price`
- **Success goal:** R² above 0.90, with an average error that is small compared to typical prices

## Dataset
Diamonds dataset (about 54,000 diamonds, 10 columns).

- Seaborn copy: https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv
- Kaggle: https://www.kaggle.com/datasets/shivam2503/diamonds

The dataset is not uploaded to this repo because of its size. It loads directly with `sns.load_dataset("diamonds")`.

## Approach

1. **Explored the data:** checked shape, data types, missing values and summary statistics, and made plots (price distribution, carat vs price).
2. **Cleaned the data:** removed 20 rows where x, y or z was 0 (impossible), and 3 rows with typing errors (y or z of 30+ mm on small diamonds). Final size: 53,917 rows.
3. **Added artificial missing values:** the original data has none, so I introduced 3% missing values in `depth`, `table`, `cut` and `clarity` to demonstrate imputation.
4. **Split the data:** 80% train / 20% test with `random_state=42`, done before any preprocessing to avoid data leakage.
5. **Preprocessed with a ColumnTransformer:**

   | Columns | Steps |
   |---|---|
   | carat, depth, table, x, y, z | Median imputer, then StandardScaler |
   | cut, clarity (ordered) | Most-frequent imputer, then OrdinalEncoder |
   | color | Most-frequent imputer, then OneHotEncoder |

6. **Built a full Pipeline:** preprocessing + Linear Regression, trained only on the training data and evaluated on the test data.

## Results

| Metric | Value |
|---|---|
| MAE | $776 |
| RMSE | $1,173 |
| R² | 0.913 |

The average price in the test set is about $3,910, so the average error is roughly 20% of a typical price.

## Key Insights
- Price is right-skewed: most diamonds are cheap, with a long tail of very expensive ones.
- Carat vs price is a curve, not a straight line, so Linear Regression struggles on large, expensive diamonds.
- The "Ideal" cut had the lowest median price. Carat drives price more than cut, and Ideal diamonds tend to be smaller.
- A pipeline keeps all preprocessing learned from training data only, which prevents data leakage.

## Limitations and Next Steps
- Try non-linear models such as Random Forest or Decision Tree
- Train on log(price) to reduce the effect of the skewed tail
- Add a volume feature (x * y * z)
- Try Ridge Regression, since carat, x, y and z are highly correlated

## Files
- `notebook.ipynb`: full analysis with explanations
- `README.md`: this file
