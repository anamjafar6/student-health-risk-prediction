# Predicting Student Health Risk - Kaggle Playground Competition

## About This Project

This was a multiclass classification competition where the goal was to predict a student's health_condition based on lifestyle and health features. There were three target classes: at-risk, unhealthy, and fit. The dataset was synthetic but inspired by real student health data, and the evaluation metric was Balanced Accuracy rather than plain accuracy — which turned out to be an important clue about the nature of the dataset.

## My Approach

I started with exploratory data analysis to understand the dataset before touching any code for modeling. This immediately revealed a heavily imbalanced target: about 86% of students were at-risk, 8% unhealthy, and only 6% fit. This explained why the competition used balanced accuracy instead of plain accuracy — a naive model that always predicts "at-risk" would get 85%+ plain accuracy while being essentially useless.

After EDA, I handled missing values (mean imputation for numeric columns, mode for categorical columns, since none of the columns had more than 12% missing data) and encoded the categorical features — ordinal encoding for features with a natural order (stress_level, sleep_quality, physical_activity_level, smoking_alcohol) and one-hot encoding for nominal features (diet_type, gender).

I built a baseline Logistic Regression model first (80.92% balanced accuracy), then moved to tree-based models — Random Forest and XGBoost — since they can capture non-linear feature interactions without needing them to be manually specified. I also did hyperparameter tuning and tried an ensemble (Random Forest + XGBoost combined via soft voting), though the biggest gains in this project didn't come from any of these — they came from two things described below.

## Key Discovery #1: Feature Engineering from Error Analysis

After training my first model, I looked at the confusion matrix instead of just the overall score. A clear pattern emerged: the model was frequently confusing unhealthy students with at-risk students, and whenever it was unsure, it defaulted to predicting at-risk (the majority class).

I checked whether stress_level alone explained this confusion, and it didn't fully — both high and medium stress levels contained a mix of at-risk and unhealthy students. So I tested whether combining stress_level with sleep_duration would separate them better.

The result was striking: among students with high stress AND less than 6 hours of sleep, 98.5% were unhealthy. Among students with high stress but normal/adequate sleep, 95% were at-risk. This was a far cleaner split than either feature showed on its own.

I turned this into a new binary feature, high_stress_low_sleep, and when I checked feature importance in my Random Forest model afterward, this engineered feature ranked as the single most important feature in the entire model — more important than either of its two parent features individually. This was a strong confirmation that domain-driven feature engineering can still add value even when using models that are theoretically capable of learning interactions on their own.

## Key Discovery #2: Class Weighting

Even after adding the new feature, balanced accuracy plateaued around 85-86%. Looking at the classification report, I noticed that recall for the minority classes (fit and unhealthy) was consistently much lower than their precision — the model was accurate when it predicted these classes, but it wasn't predicting them often enough.

I applied sample weighting (class_weight='balanced') when training XGBoost, which forces the model to penalize mistakes on minority classes more heavily during training. This produced the single biggest jump in the entire project — balanced accuracy went from 85.95% to 90.93%. Recall for fit and unhealthy jumped to over 90%, though precision for those classes dropped noticeably as a trade-off. Since the competition metric rewards recall specifically, this trade-off was worth it for the leaderboard score, even though a more "precision-conscious" version of the model (using smaller custom weights instead of the default 'balanced' weights) might be more appropriate in a real-world deployment setting.

## Results

| Model | Balanced Accuracy |
|---|---|
| Naive Baseline (always predict at-risk) | 33.3% |
| Logistic Regression | 80.92% |
| Logistic Regression + high_stress_low_sleep | 82.33% |
| Random Forest | 85.42% |
| XGBoost (tuned) | 85.95% |
| XGBoost + class_weight='balanced' | **90.93%** |

**Final Kaggle Leaderboard Score:** 0.89885

## What I Learned

- Balanced accuracy and plain accuracy can tell completely different stories on imbalanced data — a model can look great on one and mediocre on the other.
- The most useful features weren't the ones I picked from intuition alone (I originally guessed diet_type would matter — it turned out to be one of the weakest features). They came from digging into what the model was actually getting wrong.
- Not every feature idea works. I tried a ratio feature (calorie_expenditure / exercise_duration) that had to be discarded due to division instability, and another feature (active_high_steps) that showed a real but weak pattern in EDA and ended up adding zero improvement once the model was retrained — XGBoost had likely already captured that signal from the raw features.
- Hyperparameter tuning and ensembling gave very small or even negative returns compared to addressing the core class imbalance problem directly. The biggest lesson here was learning where to actually invest effort — not every technique that "sounds like it should help" ends up mattering as much as expected.
- A single scaling bug (applying StandardScaler twice by accident) completely broke my first submission and predicted almost no unhealthy cases at all — a good reminder to sanity-check prediction distributions before submitting, not just trust that the code ran without errors.

## What I'd Do Differently Next Time

- Build the cleaning/encoding/scaling steps as an sklearn Pipeline from the start, instead of manually repeating the same steps for train and test data separately — I ran into this exact repetitive-code problem during the final submission step.
- Use k-fold cross-validation instead of a single train-test split, to get a more reliable estimate of model performance rather than relying on one lucky/unlucky split.
- Spend more structured time on error analysis earlier in the process, since it was consistently the source of the most valuable improvements in this project.
