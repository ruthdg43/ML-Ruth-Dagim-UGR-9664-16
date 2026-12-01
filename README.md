# Lab 5: Predicting Ticket Escalation

**Notebook:** `decision_tree_practice.ipynb` (random seed 42)

---

## 1. Data and split

- The dataset has 1,000 service tickets. I want to predict `escalated` (1 = yes, 0 = no).
- Some values are missing: `team_experience` (40), `customer_tenure` (60) and `channel` (20).
- About 71% of tickets were not escalated and 29% were. Because the classes are uneven, accuracy can be misleading, so I used F1 and ROC-AUC.
- I split the data 80/20 with stratification and seed 42. That gave 800 training tickets and 200 test tickets. I did not touch the test set until the end.
- For missing values I used the median for numbers and the most common value for categories. Then I one-hot encoded the categories. All of this is inside a pipeline, so no test data leaks into training.

## 2. Comparing the models (5-fold CV, training data only)

| Model | CV F1 | CV ROC-AUC | Train–CV gap (AUC) |
|---|---|---|---|
| Decision tree (default) | 0.432 ± 0.038 | 0.597 ± 0.024 | 0.40 |
| Random forest (default) | 0.387 ± 0.061 | 0.654 ± 0.025 | 0.35 |
| Gradient boosting (default) | 0.397 ± 0.046 | 0.696 ± 0.022 | 0.26 |
| Decision tree (tuned) | 0.415 ± 0.033 | 0.682 ± 0.021 | 0.17 |
| Random forest (tuned) | 0.291 ± 0.057 | 0.721 ± 0.023 | 0.12 |
| **Gradient boosting (tuned)** | 0.319 ± 0.026 | **0.722 ± 0.015** | **0.11** |

## 3. Tuning

I used GridSearchCV with the same 5 folds on the training data only.

| Model | What I tried | What was selected |
|---|---|---|
| Decision tree | max_depth [2,3,4,5,6,8], min_samples_leaf [5,10,20,40], ccp_alpha [0,0.001,0.005] | depth 6, leaf 5, alpha 0.001 |
| Random forest | max_depth [4,6,10,None], min_samples_leaf [1,5,10], max_features [sqrt, 0.5] | depth 4, leaf 1, sqrt |
| Gradient boosting | n_estimators [50,100,200], learning_rate [0.03,0.1], max_depth [1,2,3] | 50 trees, rate 0.03, depth 3 |

I picked **gradient boosting** because it had the best CV ROC-AUC.

## 4. Final test result (used once, threshold 0.5)

| | Predicted no | Predicted yes |
|---|---|---|
| **Actually no** | 137 | 6 |
| **Actually yes** | 46 | 11 |

ROC-AUC 0.705, accuracy 0.74, precision 0.65, recall 0.19, F1 0.30.

## 5. Reflection questions

**1. Which model had the best mean CV F1? Was the difference large?**
The default decision tree had the best F1 (0.432). But the difference from the other models is only about 0.04, which is about the same as the fold-to-fold variation (0.04 to 0.06). So I can't say it is really better. For AUC, boosting was best and the gaps were bigger than the variation.

**2. Which model had the largest train–CV gap?**
The default decision tree. It scored 1.00 AUC on the training data but only 0.60 in CV, so the gap is 0.40. It memorized the training data.

**3. How did tuning change complexity?**
All the models got simpler and the gaps got smaller. The tree went from about 190 leaves to 34. The forest used shallow trees (depth 4). Boosting went from 100 trees to 50. CV AUC also went up for all three models.

**4. What are the consequences of false positives and false negatives?**
- A false positive means we flag a ticket that would not have escalated. This wastes staff time.
- A false negative means we miss a ticket that really escalates. The customer waits and we might miss a deadline. This is worse.

My model missed 46 out of 57 real escalations at threshold 0.5, so the threshold should be lowered.

**5. Would I recommend the selected model if transparent rules were mandatory?**
No. Boosting is made of many trees, so you can't read it as rules. I would use the tuned decision tree instead. It is only about 0.04 lower in AUC, and its F1 is not lower.

## 6. Recommendation

I recommend gradient boosting with a lower threshold of about 0.3. If transparent rules are required, I would use the tuned decision tree instead.

The results are not very strong. The data is noisy and none of the models separates escalated tickets very well. In cross-validation, tuned gradient boosting had the best ROC-AUC (0.722 ± 0.015). The random forest was almost the same (0.721 ± 0.023), and the decision tree was lower (0.682 ± 0.021). I chose boosting over the forest only because it varied less between folds and had a slightly smaller train–CV gap (0.11 against 0.12). Its average was not clearly better. For F1 at the default threshold, no model clearly won, because the differences were about as big as the fold variation.

Tuning mattered more than which model I picked. The untuned trees and forests got a perfect 1.00 on training data but only 0.60 to 0.65 in cross-validation, which is overfitting. Limiting depth and the number of trees reduced the gap and improved the CV AUC of every model. Compute cost did not matter, because every model trains in under half a second on 1,000 tickets. So the choice should be based on accuracy, stability and transparency.

On the test set, the final model had an AUC of 0.705, which is close to its CV score, so it did not overfit the folds. But at the default threshold of 0.5 it found only 11 of the 57 real escalations (recall 0.19). It had 46 false negatives and only 6 false positives. That is not a good balance. A missed escalation can mean an unhappy customer and a missed deadline, while a false alarm only wastes some staff time. So missing escalations is the more costly mistake, and the threshold should be lowered. Using out-of-fold predictions on the training data only, a threshold of 0.3 raised recall from 0.22 to 0.59 and F1 from 0.32 to 0.53. The cost is about four times as many false alarms. The final threshold should be chosen using the team's real costs.

If transparent rules are mandatory, I would not use boosting, because it combines many trees and can't be checked as a set of rules. The tuned decision tree is a short list of if-then rules. It loses only about 0.04 of CV AUC and its F1 (0.42) is not lower. Its weakness is that it is unstable, so small changes in the data can change its splits.

Limitations: the dataset is small and synthetic, and the test set has only 57 escalations, so the results are uncertain. Performance should be checked after deployment.

## 7. How to run

Run all cells in `decision_tree_practice.ipynb` (Part B). The seed is `RANDOM_STATE = 42`.
