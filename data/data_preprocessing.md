# Data Preprocessing Guide

## Handling Missing Values
Real datasets almost always contain missing values. The simplest option is to drop rows with missing values using pandas dropna, but this wastes data when many rows are affected. Imputation replaces missing values with an estimate: the mean or median for numeric columns and the most frequent value (mode) for categorical columns. The median is preferred over the mean when the column has outliers or a skewed distribution. More advanced approaches include KNN imputation and iterative imputation, where each feature is modelled as a function of the other features.

## Feature Scaling
Many algorithms, such as k-nearest neighbours, support vector machines and gradient descent based models, are sensitive to the scale of features. Standardization, implemented in scikit-learn as StandardScaler, transforms each feature to have zero mean and unit variance. Min-max normalization, implemented as MinMaxScaler, rescales each feature into the range 0 to 1. RobustScaler uses the median and interquartile range and is less affected by outliers. Tree-based models such as random forests do not require feature scaling. The scaler must be fitted on the training set only and then applied to the test set, otherwise information leaks from the test data.

## Encoding Categorical Variables
Machine learning models need numeric input, so categorical columns must be encoded. One-hot encoding creates a binary column for each category and is suitable for nominal variables with few categories. Label encoding or ordinal encoding maps each category to an integer and is suitable for ordinal variables such as low, medium and high. For high-cardinality columns such as city names or product IDs, target encoding or frequency encoding is often used to avoid creating thousands of columns.

## Outlier Detection
An outlier is an observation that is far from the rest of the data. The IQR rule marks a point as an outlier if it lies below Q1 minus 1.5 times IQR or above Q3 plus 1.5 times IQR, where IQR is Q3 minus Q1. The z-score method marks points whose absolute z-score is greater than 3. Isolation Forest is a model-based method that isolates anomalies using random splits. Outliers should not be removed blindly; first check whether they are data entry errors or genuine rare events.

## Train-Test Split and Data Leakage
Data must be split into training and test sets before any preprocessing step that learns from the data. Data leakage happens when information from the test set, or from the future, is used during training, which makes evaluation results look unrealistically good. Using a scikit-learn Pipeline ensures that imputers, scalers and encoders are fitted only on the training folds during cross-validation.
