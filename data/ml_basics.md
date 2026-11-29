# Machine Learning Basics — Lecture Notes

## Overfitting and Underfitting
A model overfits when it learns the noise in the training data instead of the underlying pattern. Such a model has very low training error but high error on unseen test data. Underfitting is the opposite problem: the model is too simple to capture the structure of the data, so both training and test error are high. A decision tree grown to full depth is a classic example of an overfitting model, while a linear model fitted to strongly curved data tends to underfit.

## Bias-Variance Tradeoff
The expected prediction error of a model can be decomposed into three parts: bias squared, variance, and irreducible noise. Bias measures how far the average prediction is from the true value; high bias causes underfitting. Variance measures how much predictions change when the model is trained on a different sample; high variance causes overfitting. Increasing model complexity usually lowers bias but raises variance, so the goal is to find the complexity that minimises total error.

## Cross-Validation
K-fold cross-validation splits the dataset into k equal parts called folds. The model is trained on k minus 1 folds and validated on the remaining fold, and this is repeated k times so that every fold is used once for validation. The k validation scores are averaged to estimate generalisation performance. A common choice is k equals 5 or 10. Stratified k-fold keeps the class proportions equal in every fold and is preferred for imbalanced classification problems. Leave-one-out cross-validation is the extreme case where k equals the number of samples.

## Regularization
Regularization adds a penalty on model weights to the loss function to discourage overly complex models. L2 regularization, used in Ridge regression, adds the sum of squared weights and shrinks all weights towards zero. L1 regularization, used in Lasso regression, adds the sum of absolute weights and can set some weights exactly to zero, which performs automatic feature selection. Elastic Net combines both penalties. The strength of the penalty is controlled by a hyperparameter usually called lambda or alpha, which is chosen with cross-validation.

## Gradient Descent
Gradient descent minimises a loss function by repeatedly moving the parameters in the direction of the negative gradient. The learning rate controls the step size: a learning rate that is too large makes the loss diverge, while one that is too small makes training very slow. Stochastic gradient descent updates parameters using one sample at a time, and mini-batch gradient descent uses small batches such as 32 or 64 samples, which is the standard approach in deep learning.
