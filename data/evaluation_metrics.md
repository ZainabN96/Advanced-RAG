# Evaluation Metrics

## Classification Metrics
Accuracy is the fraction of predictions that are correct, but it is misleading on imbalanced datasets: a model that always predicts the majority class can reach 99 percent accuracy when only 1 percent of samples are positive. Precision is the fraction of predicted positives that are truly positive, computed as true positives divided by true positives plus false positives. Recall, also called sensitivity, is the fraction of actual positives that the model finds, computed as true positives divided by true positives plus false negatives. The F1 score is the harmonic mean of precision and recall and is useful when both matter.

## Confusion Matrix
A confusion matrix is a table that compares predicted labels with actual labels. For binary classification it has four cells: true positives, false positives, true negatives and false negatives. In medical diagnosis, false negatives are usually more costly than false positives, so recall is prioritised.

## ROC Curve and AUC
The ROC curve plots the true positive rate against the false positive rate at different classification thresholds. The area under the ROC curve, called ROC-AUC, summarises the curve into a single number between 0 and 1, where 0.5 means random guessing and 1.0 means perfect ranking. For highly imbalanced problems the precision-recall curve and its area (PR-AUC) are often more informative than ROC-AUC.

## Regression Metrics
Mean Absolute Error (MAE) is the average absolute difference between predictions and true values. Mean Squared Error (MSE) squares the errors before averaging, so it penalises large errors more heavily; Root Mean Squared Error (RMSE) is its square root and is in the same unit as the target. The coefficient of determination, R squared, measures the proportion of variance in the target explained by the model.

## Retrieval Metrics
Information retrieval and RAG systems are evaluated with ranking metrics. Hit Rate at k (Hit@k) is the fraction of queries for which at least one relevant document appears in the top k results. Mean Reciprocal Rank (MRR) averages 1 divided by the rank of the first relevant result across queries, so a relevant result at rank 1 scores 1.0 and at rank 4 scores 0.25. Precision at k measures the fraction of the top k results that are relevant. NDCG (Normalized Discounted Cumulative Gain) also rewards placing highly relevant documents near the top.
