# COSC-3107 Machine Learning — Detailed Lecture Notes

> **How to use these notes:** The slide topics, examples, terminology, dataset descriptions, code, and numerical outputs are retained where they are visible in the slides. Equations and worked calculations are written out to make the ideas easier to study. Where a slide contains only a heading or a figure without readable numerical detail, that limitation is stated rather than inventing the missing slide result. Any extra numerical example is labelled as an explanatory example which is recommended to explore for your own intuition.
### Good Luck for your exams

---

# Lecture 18 — Linear Model (Classifier)

## 1. What is a Linear Model?

A **linear model** makes predictions using a linear function of the input features. Linear models are widely used in practice and have been studied for many decades.

A dataset generally contains:
- **Samples / observations:** individual data points.
- **Features:** input variables used to make a prediction.
- **Target:** the value or class that the model is trying to predict.
- **Parameters:** values learned by the model from training data.

For a regression problem, the model predicts a numerical value. For a classification problem, a linear score is used to distinguish classes; a decision rule then maps the score to a class.

## 2. Principle of a Linear Model

### 2.1 General prediction equation

For one data point with $p$ input features, a linear regression model predicts:

$$
\hat y = w_0x_0+w_1x_1+\cdots+w_{p-1}x_{p-1}+b
$$

Equivalently,

$$
\boxed{\hat y=\mathbf{w}^{T}\mathbf{x}+b}
$$

where:
- $\mathbf{x}=[x_0,x_1,\ldots,x_{p-1}]^T$ is the feature vector;
- $\mathbf{w}=[w_0,w_1,\ldots,w_{p-1}]^T$ is the vector of learned weights or coefficients;
- $b$ is the intercept or bias;
- $\hat y$ is the predicted target.

The model learns the values of $\mathbf{w}$ and $b$ from the training data.

### 2.2 Single-feature model

With one feature, the formula becomes:

$$
\boxed{\hat y=w_0x_0+b}
$$

This is the familiar equation of a straight line:

$$
y=mx+c
$$

The correspondence is:
- $w_0$: slope of the line;
- $b$: y-axis intercept, the point where the line crosses the y-axis.

**Interpretation:** If $w_0$ is positive, the prediction increases as the feature increases. If $w_0$ is negative, the prediction decreases as the feature increases. The magnitude of the coefficient indicates how strongly the prediction changes for a one-unit change in that feature, with other features held fixed.

### 2.3 Multiple features: weighted sum

With several features, every feature has its own coefficient:

$$
\hat y=w_0x_0+w_1x_1+\cdots+w_{p-1}x_{p-1}+b
$$

The predicted response is therefore a **weighted sum** of the input features plus an intercept. Weights may be positive or negative.

Geometrically:
- one feature: the model is a line;
- two features: the model is a plane;
- more than two features: the model is a hyperplane in a higher-dimensional feature space.

### 2.4 The `make_wave` line shown in the lecture

The slide's fitted one-feature model reports:

$$
w_0=0.394,\qquad b=-0.031804343026759746
$$

Thus its fitted prediction equation is approximately:

$$
\boxed{\hat y=0.394x-0.0318}
$$

The slope is around $0.4$, as the slide notes. The intercept is slightly below zero, so the line crosses the y-axis just below zero.

### 2.5 Why a linear model can look restrictive

For a one-dimensional curved dataset, a straight line may fail to capture small bends and local patterns. Compared with a flexible method such as K-nearest neighbours regression, the line may appear to lose detail.

This is the consequence of the model's assumption: the target is represented as a linear combination of the features. This assumption may be restrictive for some datasets.

However, the lecture emphasizes that one-dimensional examples can give a misleading impression. With many useful features, linear models can be powerful. In particular, if the number of features exceeds the number of training observations, a linear model may be able to fit the training targets perfectly. Perfect training fit does not automatically mean good performance on unseen data.

### 2.6 Different linear regression models

There are many linear models for regression. They use the same general prediction form, but differ in:
1. how the parameters $w$ and $b$ are learned;
2. how model complexity is controlled.

The next lecture discusses Ridge and Lasso, which add regularization to ordinary least squares.

---

## 3. Objective Function and Model Performance

### 3.1 Linear regression / Ordinary Least Squares (OLS)

**Linear regression**, also called **ordinary least squares (OLS)** in this context, is the simplest and most classic linear regression method.

It chooses weights and an intercept to minimize the mean squared difference between predictions and actual target values on the training set.

For $n$ training observations, the residual for observation $i$ is:

$$
e_i=y_i-\hat y_i
$$

The **sum of squared errors** is:

$$
SSE=\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

The **mean squared error (MSE)** is:

$$
\boxed{MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
$$

OLS chooses the parameters that minimize this quantity:

$$
\boxed{\min_{\mathbf{w},b}\frac{1}{n}
\sum_{i=1}^{n}\left(y_i-(\mathbf{w}^{T}\mathbf{x}_i+b)\right)^2}
$$

The square makes large prediction errors contribute more heavily than small errors.

**Important point from the slides:** ordinary linear regression has no regularization parameter to control model complexity. It can therefore overfit when the feature representation is complex or contains many features.

### 3.2 Fitted values and residuals

After fitting a model:
- **Fitted values** are the predictions made for the observations: $\hat y_i$.
- **Residuals** are the differences between the actual and fitted values: $e_i=y_i-\hat y_i$.

A residual is positive when the model underpredicts and negative when it overpredicts.

In scikit-learn, the general workflow is:
1. fit the estimator using training data;
2. call `predict` to obtain fitted/predicted values;
3. compare predictions with actual targets to obtain errors or residuals.

The lecture notes that this `fit` / `predict` pattern is common to scikit-learn models.

### 3.3 Root Mean Squared Error (RMSE)

The lecture identifies **root mean squared error (RMSE)** as an important regression performance metric.

$$
\boxed{RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}}
$$

Steps:
1. subtract each prediction from its actual target;
2. square each error;
3. calculate the average of the squared errors;
4. take the square root.

**Interpretation:**
- RMSE measures the typical size of prediction errors.
- It is expressed in the same units as the target variable.
- Smaller RMSE indicates more accurate predictions, when comparing models on the same target and dataset.
- Because errors are squared, large errors receive extra weight.

#### Worked RMSE example (explanatory example)

Suppose actual values are $y=[3,5,7]$ and predictions are $\hat y=[2,5,8]$.

| Observation | Actual $y_i$ | Prediction $\hat y_i$ | Error $y_i-\hat y_i$ | Squared error |
|---|---:|---:|---:|---:|
| 1 | 3 | 2 | 1 | 1 |
| 2 | 5 | 5 | 0 | 0 |
| 3 | 7 | 8 | -1 | 1 |

$$
MSE=\frac{1+0+1}{3}=\frac{2}{3}
$$

$$
RMSE=\sqrt{\frac{2}{3}}\approx0.816
$$

### 3.4 Residual Standard Error (RSE)

The slides also introduce **residual standard error (RSE)**. With $p$ predictors, the common form is:

$$
\boxed{RSE=\sqrt{\frac{RSS}{n-p-1}}}
$$

where:
- $RSS=\sum_{i=1}^{n}(y_i-\hat y_i)^2$ is residual sum of squares;
- $n$ is the number of observations;
- $p$ is the number of predictors;
- $n-p-1$ is the residual degrees of freedom when an intercept is included.

RSE estimates the standard deviation of the residual error after accounting for the fitted parameters. Unlike RMSE's denominator $n$, this form accounts for the degrees of freedom used to estimate the coefficients.

Let's understand with an example.

### **Example**

Suppose you have a dataset containing 100 students, and you want to predict their exam scores using three predictors:

| Variable     | Meaning     |
| ------------ | ----------- |
| Study hours  | Predictor 1 |
| Attendance   | Predictor 2 |
| Previous GPA | Predictor 3 |

Here:

- $n = 100$ (100 students)
- $p = 3$ (3 predictors)
- Intercept = 1 additional parameter.

Therefore, the residual degrees of freedom are:

$$
n-p-1 = 100-3-1 = 96
$$

### **Why do we subtract&#x20;**`p + 1`**?**

Because we use the observations to estimate:

- `p` predictor coefficients.
- `1` intercept coefficient.

These estimated parameters consume degrees of freedom.

### 3.5 Coefficient of determination: $R^2$

The **coefficient of determination**, also called **R-squared** or $R^2$, measures the proportion of variation in the target that is accounted for by the regression model.

$$
\boxed{R^2=1-\frac{SS_{\mathrm{res}}}{SS_{\mathrm{tot}}}}
$$

where:

$$
SS_{\mathrm{res}}=\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

and

$$
SS_{\mathrm{tot}}=\sum_{i=1}^{n}(y_i-\bar y)^2
$$

Here, $\bar y$ is the mean of the observed target values.

**Interpretation in the lecture:**
- $R^2=1$: predictions explain all observed variation in the evaluated data.
- $R^2=0$: the model is no better, in squared-error terms, than predicting the target mean.
- A value closer to 1 generally indicates a better fit.
- The slides describe the usual range as 0 to 1; mathematically, test-set $R^2$ can be negative if the model performs worse than the mean baseline.

The denominator $SS_{\mathrm{tot}}$ is proportional to the variance of $Y$.

## **1. What does R-squared actually measure?**

R-squared tells us:

**How much of the variation in the actual target values can be explained by our regression model?**

For example, suppose you want to predict students' exam scores based on their study hours.

You collect data from five students and train a Linear Regression model.

Your model produces predictions, but those predictions might not exactly match the students' actual exam scores.

R-squared measures how well your model accounts for the differences in those actual scores.

## **2. What does "observed" mean?**

This is important!

**Observed values are the actual values collected from your dataset.**

They are not predictions made by your model.

Consider this dataset:

| Student | Study hours | Observed score (actual) | Predicted score |
| ------- | ----------- | ----------------------- | --------------- |
| A       | 2           | 50                      | 55              |
| B       | 3           | 60                      | 62              |
| C       | 4           | 70                      | 68              |
| D       | 5           | 80                      | 78              |
| E       | 6           | 90                      | 87              |

Here:

- Observed score ($y_i$): Actual exam score.
- Predicted score ($\hat y_i$): Score estimated by the regression model.
- Mean ($\bar y$): Average of all actual exam scores.

The observed values are:

$$
y = [50,60,70,80,90]
$$

Their mean is:

$$
\bar y = \frac{50+60+70+80+90}{5}=70
$$

## **3. Understanding the R-squared formula**

$$
R^2=1-\frac{SS_{res}}{SS_{tot}}
$$

There are two important components.

### **A. Residual Sum of Squares (SSres)**

This measures how far your model's predictions are from the actual observed values.

$$
SS_{res}=\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

Let's calculate it using our example:

| Student | Actual | Predicted | Difference | Squared difference |
| ------- | ------ | --------- | ---------- | ------------------ |
| A       | 50     | 55        | -5         | 25                 |
| B       | 60     | 62        | -2         | 4                  |
| C       | 70     | 68        | 2          | 4                  |
| D       | 80     | 78        | 2          | 4                  |
| E       | 90     | 87        | 3          | 9                  |

Therefore:

$$
SS_{res}=25+4+4+4+9
$$

$$
\boxed{SS_{res}=46}
$$

In simple words: This tells us how much prediction error remains in our model.

### **B. Total Sum of Squares (SStot)**

This measures how much the actual observed values vary around their mean.

$$
SS_{tot}=\sum_{i=1}^{n}(y_i-\bar y)^2
$$

Remember, our observed values were:

$$
[50,60,70,80,90]
$$

And their mean was 70.

| Student | Actual score | Mean | Difference | Squared difference |
| ------- | ------------ | ---- | ---------- | ------------------ |
| A       | 50           | 70   | -20        | 400                |
| B       | 60           | 70   | -10        | 100                |
| C       | 70           | 70   | 0          | 0                  |
| D       | 80           | 70   | 10         | 100                |
| E       | 90           | 70   | 20         | 400                |

Therefore:

$$
SS_{tot}=400+100+0+100+400
$$

$$
\boxed{SS_{tot}=1000}
$$

In simple words: This tells us how much variation exists in the actual exam scores before using our regression model.

## **4. Now calculate R-squared**

We have:

- $SS_{res}=46$
- $SS_{tot}=1000$

Substitute these values:

$$
R^2=1-\frac{46}{1000}
$$

$$
R^2=1-0.046
$$

$$
\boxed{R^2=0.954}
$$

R² = 95.4%

This means our regression model accounts for 95.4% of the variation in the observed exam scores.

The remaining 4.6% is not explained by the model.

## **5. Understanding R-squared values**

| R² value    | Interpretation                                                  |
| ----------- | --------------------------------------------------------------- |
| 1.0 (100%)  | Perfect fit                                                     |
| 0.9 (90%)   | Very high explained variation                                   |
| 0.7 (70%)   | 70% of variation explained                                      |
| 0.5 (50%)   | 50% of variation explained                                      |
| 0.0 (0%)    | No improvement over predicting the mean, in squared-error terms |
| -0.2 (-20%) | Worse than predicting the mean                                  |

One interesting point: R-squared can be negative on test data. This happens when your model makes worse predictions than simply predicting the average target value.

**One important distinction for your exam:**

| Metric      | What does it measure?                                 |
| ----------- | ----------------------------------------------------- |
| RSS / SSres | Total squared prediction errors                       |
| RSE         | Estimated standard deviation of residual errors       |
| RMSE        | Root mean squared prediction error                    |
| R²          | Proportion of target variation explained by the model |

**Use:** $R^2$ is particularly useful for explanatory uses of regression, where we want to assess how well the model fits the data.

### 3.6 Adjusted $R^2$

The slides mention that R also reports **adjusted R-squared**. Adjusted $R^2$ accounts for degrees of freedom and penalizes adding predictors that do not provide enough improvement.

A common formula is:

$$
\boxed{R^2_{\mathrm{adj}}=
1-(1-R^2)\frac{n-1}{n-p-1}}
$$

where $n$ is the number of observations and $p$ is the number of predictors.

Ordinary $R^2$ cannot decrease merely because another predictor is added to a least-squares model. Adjusted $R^2$ can decrease when the added predictor does not justify the extra complexity.

---

## 4. Worked Example — Regression: `make_wave` (Single Feature)

### 4.1 Dataset and model

The slides use the `make_wave` synthetic dataset with:
- 60 samples;
- one input feature;
- a training/test split using `random_state=42`;
- scikit-learn's `LinearRegression`.

The slide's code is:

```python
from sklearn.linear_model import LinearRegression
X, y = mglearn.datasets.make_wave(n_samples=60)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42
)

lr = LinearRegression().fit(X_train, y_train)
```

### 4.2 Coefficients and intercept

The slides explain:
- `coef_` stores the slope parameters / weights / coefficients;
- `intercept_` stores the offset / intercept;
- `intercept_` is a single floating-point number;
- `coef_` is a NumPy array with one entry for every input feature.

Since `make_wave` has one feature, `lr.coef_` contains one entry.

The slide's displayed output is:

```text
lr.coef_: [0.394]
lr.intercept_: -0.031804343026759746
```

Therefore:

$$
\hat y=0.394x-0.031804343
$$

### 4.3 Training and test performance

The slide reports:

```text
Training set score: 0.67
Test set score:     0.66
```

These scores are $R^2$ scores in scikit-learn.

**Interpretation:** An $R^2$ around 0.66 is not especially strong. However, the training and test scores are very close. The lecture interprets this as likely **underfitting rather than overfitting**.

- **Underfitting:** the model is too simple to capture the important pattern, so both training and test performance are limited.
- **Overfitting:** the model fits training data very well but performs substantially worse on unseen test data.

The close scores alone do not prove underfitting in every possible situation, but in this slide's example they support that interpretation.

---

## 5. Worked Example — Regression: Boston Housing (Multiple Features)

### 5.1 Dataset

The slides use the extended Boston Housing dataset and state that it has:
- 506 samples;
- 105 derived features.

The example loads the dataset, splits it into training and test sets, and fits `LinearRegression`.

The visible code begins:

```python
X, y = mglearn.datasets.load_extended_boston()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=0
)

lr = LinearRegression().fit(X_train, y_train)
```

The extended dataset contains derived feature combinations, making the feature representation more complex than the single-feature `make_wave` example.

### 5.2 Training versus test performance

The slide explains that the linear regression model predicts very accurately on the training set, but its $R^2$ on the test set is much worse.

This difference is a clear sign of **overfitting**:
- the model has learned the training data very closely;
- the learned relationship does not generalize as well to unseen data;
- the model's complexity is too high relative to the available data.

The slide therefore motivates trying a model that can control complexity. Ridge and Lasso, covered in Lecture 19, are such models.

---

## 6. Lecture 18 Summary

The lecture covers:
1. **Linear model:** prediction is a linear function of input features.
2. **Principle:** weights multiply features and the intercept shifts the prediction.
3. **OLS:** learns coefficients by minimizing squared prediction errors.
4. **RMSE:** square root of average squared error; lower is better.
5. **RSE:** residual error estimate adjusted for degrees of freedom.
6. **$R^2$:** proportion of target variation accounted for by the model.
7. **Adjusted $R^2$:** adjusts for the number of predictors.
8. **`make_wave`:** one-feature example, $R^2=0.67$ training and $0.66$ test; likely underfitting.
9. **Boston Housing:** 506 samples and 105 derived features; large training/test performance gap indicates overfitting.

---

# Lecture 19 — Ridge and Lasso Models (Classifiers)

## 1. Introduction: Why regularization?

Lecture 18 showed that ordinary linear regression can overfit, particularly when a dataset has many features or a complex feature representation.

**Regularization** means explicitly restricting a model to reduce overfitting. In Ridge and Lasso, the prediction equation remains linear.

What changes is the objective used to learn the coefficients. The model is asked to predict well while also keeping coefficients small.

A coefficient near zero means the corresponding feature has a relatively small influence on the prediction. Ridge and Lasso impose this preference in different ways.

---

## 2. Ridge Regression

### 2.1 What is Ridge Regression?

Ridge regression is a linear regression model and uses the same prediction formula as ordinary least squares (see Lecture 18, section 2.1).

However, Ridge does not choose coefficients only to fit the training data. It also tries to keep the magnitudes of the coefficients small.

The idea is:
- fit the training data reasonably well;
- avoid relying too heavily on any one coefficient;
- restrict model complexity;
- reduce the risk of overfitting.

This is called **L2 regularization**.

### 2.2 Ridge objective function

The Ridge objective is the sum of squared errors plus a penalty on squared coefficient magnitudes:

$$
\boxed{
\min_{\mathbf{w},b}
\left[
\sum_{i=1}^{n}
\left(y_i-(\mathbf{w}^{T}\mathbf{x}_i+b)\right)^2
+\alpha\sum_{j=1}^{p}w_j^2
\right]
}
$$

An equivalent convention divides the error term by $n$; software implementations may differ in scaling conventions, but the essential idea is the same.

The regularization penalty is:

$$
\boxed{L2\ penalty=\sum_{j=1}^{p}w_j^2}
$$

where:
- $w_j$ is a model coefficient;
- $\alpha$ controls the strength of regularization;
- the intercept is normally not penalized.

**Effect:** Ridge shrinks coefficients toward zero, but generally does not make them exactly zero.

### 2.3 Understanding the alpha parameter

The lecture emphasizes `alpha` as the parameter controlling the trade-off between model simplicity and training-set fit.

- **Large alpha:** stronger penalty; coefficients are pushed closer to zero; the model becomes more restricted. Training performance may decrease, but generalization may improve.
- **Small alpha:** weaker penalty; coefficients are less restricted; the model can fit the training data more closely.
- **Very small alpha:** Ridge becomes similar to ordinary `LinearRegression`, because the regularization effect is almost removed.

The best alpha depends on the dataset. It should be selected using validation or cross-validation rather than chosen only by looking at training performance.

### 2.4 Ridge worked example — `make_wave`

The slides repeat the one-feature `make_wave` regression example to demonstrate the Ridge workflow. The general workflow is:
1. load `make_wave`;
2. split into training and test sets;
3. create a `Ridge` model;
4. fit on training data;
5. evaluate with `.score()` on training and test data.

The slide's `make_wave` section repeats the linear model's displayed context, including the discussion of a score around 0.66 and close training/test scores. The main Ridge comparison with numerical scores is shown for the multi-feature Boston Housing example below.

### 2.5 Ridge worked example — Boston Housing, multiple features

The dataset has 506 samples and 105 derived features. The slides compare ordinary linear regression with Ridge.

Displayed Ridge result for the default `alpha=1.0`:

```text
Training set score: 0.89
Test set score:     0.75
```

The lecture's comparison says:
- Ridge training score is lower than the LinearRegression training score;
- Ridge test score is higher than the LinearRegression test score.

**Why this is useful:** Ridge is more restricted, so it is less likely to fit noise and accidental details in the training set. It may sacrifice some training accuracy while improving performance on unseen data.

The lecture says that because generalization performance is the main interest, Ridge should be chosen over ordinary LinearRegression in this example.

### 2.6 Effect of changing alpha in the Ridge example

The slides show two additional alpha values.

| Ridge model | Training $R^2$ | Test $R^2$ | Interpretation |
|---|---:|---:|---|
| `alpha=1.0` | 0.89 | 0.75 | Default example; useful generalization |
| `alpha=10` | 0.79 | 0.64 | Stronger restriction; both scores fall |
| `alpha=0.1` | 0.93 | 0.77 | Weaker restriction; best test score among these three |

**Interpretation:**
- Raising alpha from 1 to 10 pushes coefficients more strongly toward zero. The model becomes simpler, but here it underfits more and its test score decreases.
- Lowering alpha to 0.1 permits a more flexible fit. In this example, the test score improves slightly.
- A very small alpha can eventually remove most of the regularization and lead back toward the overfitting behavior of ordinary LinearRegression.

These results illustrate why alpha must be tuned for the dataset rather than assumed to have one universally best value.

### 2.7 Ridge coefficient plot

The slides plot coefficient magnitudes for:
- Ridge with `alpha=1`;
- Ridge with `alpha=10`;
- Ridge with `alpha=0.1`;
- ordinary LinearRegression.

The horizontal axis represents coefficient index and the vertical axis coefficient magnitude. As alpha increases, coefficients are generally pulled closer to zero. As alpha decreases, coefficients are allowed to become larger.

The graph visually demonstrates the strength of the L2 penalty.

---

## 3. Classification topic listed in Lecture 19

The lecture outline and summary list classification evaluation topics:
- confusion matrix;
- recall, precision, and F1 score;
- ROC and AUC;
- binary classification with the breast-cancer dataset;
- multi-class classification with the Iris dataset.

However, the detailed body of the uploaded Lecture 19 deck is primarily about **Ridge and Lasso regression**. Its breast-cancer section contains a slide whose wording refers to “Linear Regression” and repeats the Boston Housing description (506 samples and 105 derived features). That text appears inconsistent with the section heading “Breast_cancer — Binary Classification.” The slide does not provide enough readable information to reconstruct a complete classification experiment or its results.

For completeness, the classification metrics named in the outline are defined here as supporting study notes.

### 3.1 Confusion matrix (binary classification)

A confusion matrix compares actual classes with predicted classes.

| | Predicted positive | Predicted negative |
|---|---:|---:|
| **Actual positive** | True Positive (TP) | False Negative (FN) |
| **Actual negative** | False Positive (FP) | True Negative (TN) |

- **TP:** positive case correctly predicted positive.
- **TN:** negative case correctly predicted negative.
- **FP:** negative case incorrectly predicted positive.
- **FN:** positive case incorrectly predicted negative.

### 3.2 Accuracy

$$
\boxed{Accuracy=\frac{TP+TN}{TP+TN+FP+FN}}
$$

Accuracy is the fraction of all predictions that are correct. It can be misleading when classes are highly imbalanced.

### 3.3 Precision

$$
\boxed{Precision=\frac{TP}{TP+FP}}
$$

Precision asks: of all cases predicted positive, what fraction were actually positive?

High precision means relatively few false positives.

### 3.4 Recall

$$
\boxed{Recall=\frac{TP}{TP+FN}}
$$

Recall asks: of all actual positive cases, what fraction did the model identify?

High recall means relatively few false negatives.

### 3.5 F1 score

$$
\boxed{F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}}
$$

F1 is the harmonic mean of precision and recall. It is useful when both false positives and false negatives matter.

### 3.6 ROC curve and AUC

The **Receiver Operating Characteristic (ROC)** curve plots:
- True Positive Rate (TPR), which is recall;
- False Positive Rate (FPR), defined as:

$$
FPR=\frac{FP}{FP+TN}
$$

The curve shows the trade-off between identifying positives and incorrectly flagging negatives at different classification thresholds.

**AUC** is the area under the ROC curve:
- closer to 1: stronger ability to rank positive examples above negative examples;
- around 0.5: discrimination similar to random ranking;
- below 0.5: ranking is worse than random (before reversing the score direction).

### 3.7 Multi-class classification

For a problem with more than two classes, a confusion matrix has one row and one column per class. Precision, recall, and F1 can be computed for each class, then combined using:
- **macro average:** unweighted average across classes;
- **weighted average:** average weighted by each class's number of true samples;
- **micro average:** calculate global totals of TP, FP, and FN before computing the metric.

These definitions explain the metrics listed in the slide outline; they are not numerical results from the Lecture 19 deck.

---

## 4. Lasso Regression

### 4.1 What is Lasso?

Lasso is an alternative to Ridge for regularizing linear regression.

Like Ridge, Lasso restricts coefficients so they tend toward zero. However, it uses a different penalty called **L1 regularization**.

### 4.2 Lasso objective function

$$
\boxed{
\min_{\mathbf{w},b}
\left[
\sum_{i=1}^{n}
\left(y_i-(\mathbf{w}^{T}\mathbf{x}_i+b)\right)^2
+\alpha\sum_{j=1}^{p}|w_j|
\right]
}
$$

The L1 penalty is:

$$
\boxed{L1\ penalty=\sum_{j=1}^{p}|w_j|}
$$

The absolute values of the coefficients are added together.

### 4.3 Why Lasso can perform feature selection

The important consequence of L1 regularization is that some coefficients can become **exactly zero**.

When a coefficient becomes zero:
- the corresponding feature contributes nothing to the model's prediction;
- the model effectively ignores that feature;
- the model uses fewer active features.

This is a form of **automatic feature selection**.

A model with fewer non-zero coefficients can be easier to interpret and can help identify which features are most influential.

### 4.4 Ridge versus Lasso

| Property | Ridge | Lasso |
|---|---|---|
| Penalty | L2: $\sum w_j^2$ | L1: $\sum |w_j|$ |
| Effect on coefficients | Shrinks coefficients toward zero | Shrinks coefficients; some can become exactly zero |
| Feature selection | Usually retains all features | Can automatically remove features |
| Model interpretation | Coefficients are smaller, but usually all remain | Sparse model can be easier to interpret |
| Main tuning parameter | `alpha` | `alpha` |

**Memory aid:** Ridge reduces coefficient size; Lasso can reduce coefficient size and set some coefficients to zero.

### 4.5 Lasso worked example — `make_wave`

The lecture lists a Lasso regression example on the single-feature `make_wave` dataset. The slide provides the section heading but no separately readable numerical output in the extracted content. The general process is to fit `Lasso` on the training set and compare training/test performance, as with the other regression estimators.

### 4.6 Lasso worked example — Boston Housing, multiple features

The lecture applies Lasso to the extended Boston Housing dataset with 506 samples and 105 derived features.

With the default `alpha=1.0`, the slide reports:

```text
Training set score: 0.829
Test set score:     0.21
Number of features used: 4
```

The slide's interpretation:
- Lasso performs poorly on both training and test data in this setting;
- this indicates underfitting;
- only 4 of the 105 features are used.

The large alpha has pushed many coefficients to zero, leaving a very restricted model.

### 4.7 Reducing alpha

The lecture then reduces alpha to allow a more complex model.

The slide reports an example using a much smaller alpha and a larger iteration limit:

```text
Training set score: 0.90
Test set score:     0.77
Number of features used: 33
```

The exact code shown uses `max_iter=100000` to permit more optimization iterations. The slide explains:
- lower alpha allows more coefficients to remain active;
- performance improves on training and test data;
- the test performance is slightly better than Ridge in the comparison described by the lecture;
- only 33 of the 105 features are used, so the model may still be easier to understand than a full 105-feature model.

If alpha is made too small, regularization becomes weak and the model can overfit again, producing behavior similar to ordinary LinearRegression.

### 4.8 The `max_iter` parameter

The slides state that when decreasing alpha, it may also be necessary to increase `max_iter`, the maximum number of optimization iterations.

Reason:
- Lasso is optimized iteratively;
- a more demanding optimization problem may need more iterations to converge;
- if the maximum is too low, the algorithm may stop before reaching a satisfactory solution.

### 4.9 Lasso coefficient plot

The slides compare coefficient magnitudes for several Lasso alpha values and Ridge. The plot demonstrates that:
- larger Lasso alpha produces stronger shrinkage and more zero coefficients;
- smaller alpha allows more coefficients to remain non-zero;
- Lasso can therefore produce a sparse coefficient vector.

---

## 5. Lecture 19 Summary

1. **Regularization** restricts model complexity to reduce overfitting.
2. **Ridge** uses L2 regularization, penalizing squared coefficient magnitudes.
3. **Lasso** uses L1 regularization, penalizing absolute coefficient magnitudes.
4. **Alpha** controls regularization strength in both models.
5. Larger alpha means stronger restriction; smaller alpha means weaker restriction.
6. Ridge generally shrinks coefficients without making them exactly zero.
7. Lasso can make coefficients exactly zero and therefore perform feature selection.
8. In the Boston Housing example, Ridge with alpha 1 gives training $R^2=0.89$ and test $R^2=0.75$.
9. In the Lasso Boston example, alpha 1 uses only 4 of 105 features and performs poorly; reducing alpha gives a more useful model using 33 features.
10. Classification metrics are listed in the lecture outline, but the detailed slides do not provide a complete readable breast-cancer or Iris classification experiment.

---

# Lecture 20 — Decision Tree Model

## 1. What is a Decision Tree?

A **decision tree** is a widely used machine-learning model for both:
- classification tasks;
- regression tasks.

A decision tree learns a hierarchy of **if–else questions** that leads to a prediction. The idea is similar to the game of twenty questions: ask a sequence of questions that progressively narrows down the possible answer.

The goal is to reach the correct answer using a useful sequence of questions.

### 1.1 Main parts of a decision tree

- **Root node:** the first question or split, at the top of the tree.
- **Internal node:** a later question or test on a feature.
- **Branch / edge:** the outcome of a question, leading to another node.
- **Leaf / terminal node:** a final node containing the prediction.
- **Decision rule:** the feature test used to divide observations, often of the form $x_j \leq t$.

For a classification tree, a leaf predicts a class. For a regression tree, a leaf predicts a numerical value.

![A decision tree branching from feature tests to prediction leaves](images/decision-tree.svg)

*Figure: Each internal node tests a feature; each path ends at a predicted class or value.*

---

## 2. Principle of a Decision Tree

### 2.1 Animal classification example

The slides introduce an example in which the task is to distinguish among four animals:
- bears;
- hawks;
- penguins;
- dolphins.

The features used are:
1. has feathers;
2. can fly;
3. has fins.

A possible human-readable sequence of questions is:
- Does the animal have feathers?
- If yes, can it fly?
- If no, does it have fins?

The answers guide the path through the tree until a leaf identifies the animal.

The important machine-learning idea is not the particular animal questions. It is that a model learns a hierarchy of feature-based decisions from examples.

### 2.2 Learning the tree using supervised learning

Each node either:
- represents a question about a feature; or
- is a terminal leaf containing the answer.

Edges connect the possible answers to a question with the next question.

In machine learning, the animal labels are classes and the properties such as “has feathers” are features. Instead of designing the tree manually, a supervised learning algorithm learns the decision rules from labelled training data.

### 2.3 Two-moons dataset

The lecture next uses a two-dimensional classification dataset called `two_moons`:
- it consists of two half-moon-shaped groups;
- one group is blue and the other is red;
- each class contains 75 data points;
- the task is to classify a point using its two coordinates.

The slides illustrate how a decision tree successively divides the feature space into regions. Each split creates a boundary based on one feature at a time. Repeated splits produce a more detailed partition of the two-dimensional space.

**Important geometric point:** A decision tree does not normally create one smooth curved boundary. It creates axis-aligned rectangular regions by splitting one feature at a time. More splits can approximate complicated shapes, but can also make the tree overly complex.

---

## 3. Objective Function and Performance Measures

The Lecture 20 outline lists the following evaluation measures:
- for classification: confusion matrix, recall, precision, F1 score, ROC, and AUC;
- for regression: RMSE and $R^2$.

The objective used to select tree splits is distinct from the final test-set performance metric. A classification tree chooses splits that make the resulting groups purer; a regression tree chooses splits that reduce variation in target values. The slide's objective-function section is a heading without readable formula text, so the standard equations below make the listed ideas explicit.

### 3.1 impurity

1\. **Classification:** Predicting a category or class.

- Example: Is a mango Healthy or Diseased?
- Example: Is an email Spam or Not Spam?

2\. **Regression:** Predicting a numerical value.

- Example: Predicting house prices.
- Example: Predicting crop yield.

The important distinction is that classification trees try to create pure groups of classes, whereas regression trees try to create groups with similar numerical values.

## **1. Gini Impurity**

### **What is impurity?**

Imagine you have a basket containing 10 mangoes:

- 5 Healthy mangoes
- 5 Diseased mangoes

If someone randomly picks a mango, there is uncertainty about its class.

Now imagine another basket:

- 9 Healthy mangoes
- 1 Diseased mango

This basket is more predictable because most mangoes belong to the Healthy class.

**Gini impurity measures how mixed the classes are within a decision-tree node.**

A node is simply a group of observations currently being considered by the decision tree.

### **Formula**

$$
Gini=1-\sum_{k=1}^{K}p_k^2
$$

Where:

- $K$ = Number of classes.
- $p_k$ = Proportion of observations belonging to a particular class.

### **Example 1: Equal distribution**

Suppose a node contains 10 mangoes:

| Class    | Count | Proportion |
| -------- | ----- | ---------- |
| Healthy  | 5     | 0.5        |
| Diseased | 5     | 0.5        |

Applying the formula:

$$
Gini=1-(0.5^2+0.5^2)
$$

$$
=1-(0.25+0.25)
$$

$$
\boxed{Gini=0.5}
$$

This node has relatively high impurity because both classes are equally represented.

### **Example 2: Unequal distribution**

Now suppose we have:

| Class    | Count | Proportion |
| -------- | ----- | ---------- |
| Healthy  | 8     | 0.8        |
| Diseased | 2     | 0.2        |

$$
Gini=1-(0.8^2+0.2^2)
$$

$$
=1-(0.64+0.04)
$$

$$
\boxed{Gini=0.32}
$$

The impurity is now lower.

### **Example 3: Pure node**

Suppose all 10 mangoes are Healthy.

$$
Gini=1-(1^2+0^2)
$$

$$
\boxed{Gini=0}
$$

There is no impurity because every observation belongs to the same class.

Threshold 0.65

Actual Positive

Actual Negative

| TPTrue positive  | 2 |
| ---------------- | - |
| FPFalse positive | 2 |
| TNTrue negative  | 3 |
| FNFalse negative | 3 |

$\text{Precision}=\frac{TP}{TP+FP}=\frac{2}{2+2}=50\\%$

$\text{Recall}=\frac{TP}{TP+FN}=\frac{2}{2+3}=40\\%$

Threshold

Give feedback

**Remember:** Lower Gini impurity means a purer node. A Gini value of zero means a perfectly pure node.

## **2. Entropy**

Entropy is another way of measuring impurity or uncertainty in a decision-tree node.

Think of it this way:

- If all observations belong to one class, there is no uncertainty.
- If observations are equally distributed across classes, uncertainty is higher.

### **Formula**

$$
H=-\sum_{k=1}^{K}p_k\log_2(p_k)
$$

Where:

- $H$ = Entropy.
- $p_k$ = Proportion of observations in class $k$.
- $\log_2$ = Logarithm with base 2.

### **Example 1: Equal distribution**

Suppose we have 10 mangoes:

- 5 Healthy
- 5 Diseased

Therefore:

$$
H=-[0.5\log_2(0.5)+0.5\log_2(0.5)]
$$

We know:

$$
\log_2(0.5)=-1
$$

Therefore:

$$
H=-[0.5(-1)+0.5(-1)]
$$

$$
\boxed{H=1}
$$

This represents maximum entropy for two classes.

### **Example 2: Unequal distribution**

Suppose we have:

- 8 Healthy
- 2 Diseased

$$
H=-[0.8\log_2(0.8)+0.2\log_2(0.2)]
$$

Using:

$$
\log_2(0.8)\approx-0.322
$$

$$
\log_2(0.2)\approx-2.322
$$

Therefore:

$$
H=-[0.8(-0.322)+0.2(-2.322)]
$$

$$
\boxed{H\approx0.722}
$$

Entropy has decreased because the node is now more dominated by one class.

### **Example 3: Pure node**

Suppose:

- 10 Healthy
- 0 Diseased

$$
H=-[1\log_2(1)+0\log_2(0)]
$$

Since $\log_2(1)=0$, and we use the convention $0\log(0)=0$:

$$
\boxed{H=0}
$$

**Remember:** Lower entropy means less uncertainty and a purer node.

## **3. Information Gain / Impurity Reduction**

Now comes the most important part: How does a decision tree decide where to split?

Imagine you have 10 mangoes in one parent node:

- 5 Healthy
- 5 Diseased

Its Gini impurity is 0.5.

You want to divide these mangoes into two child nodes using some feature, such as leaf color.

The decision tree evaluates whether this split makes the resulting groups purer.

### **Understanding parent and child nodes**

**Parent node**

# **10 mangoes**

5 Healthy + 5 Diseased

Gini = 0.50

Split using leaf color

**Left child**

# **5**

5 Healthy, 0 Diseased

Gini = 0

**Right child**

# **5**

0 Healthy, 5 Diseased

Gini = 0

Illustrative split: each child contains only one class.

Look what happened:

- Before splitting: Gini = 0.5.
- After splitting: Both child nodes have Gini = 0.

This is an excellent split!

### **Weighted impurity after splitting**

We use:

$$
I_{\text{after}}= \frac{N_L}{N}I(L)+ \frac{N_R}{N}I(R)
$$

Where:

- $N$ = Total observations in parent.
- $N_L$ = Observations in left child.
- $N_R$ = Observations in right child.
- $I(L)$ = Impurity of left child.
- $I(R)$ = Impurity of right child.

In our example:

$$
I_{\text{after}}= \frac{5}{10}(0)+\frac{5}{10}(0)
$$

$$
\boxed{I_{\text{after}}=0}
$$

### **Calculate impurity reduction**

$$
\Delta I=I(\text{parent})-I(\text{after})
$$

$$
=0.5-0
$$

$$
\boxed{\Delta I=0.5}
$$

This means the split completely eliminated the parent node's impurity.

### **What if the split is not perfect?**

Suppose the children contain:

| Node        | Healthy | Diseased | Gini |
| ----------- | ------- | -------- | ---- |
| Parent      | 5       | 5        | 0.50 |
| Left child  | 4       | 1        | 0.32 |
| Right child | 1       | 4        | 0.32 |

Weighted impurity:

$$
I_{\text{after}}= \frac{5}{10}(0.32)+ \frac{5}{10}(0.32)
$$

$$
=0.32
$$

Impurity reduction:

$$
\Delta I=0.50-0.32
$$

$$
\boxed{\Delta I=0.18}
$$

The split is useful, but not as good as the previous one.

**Important:** A decision tree evaluates possible splits and generally prefers the split that produces the greatest impurity reduction.

The same principle applies when using entropy instead of Gini impurity.

For entropy, impurity reduction is commonly called **Information Gain**.

$$
IG=H(\text{parent})-H(\text{after})
$$

## **4. Regression Tree Split Criterion**

So far, we have discussed classification trees, where the target is categorical.

Now let's understand what happens when the target is numerical.

For example, suppose we want to predict mango production in kilograms based on rainfall, temperature, and soil conditions.

Our target values might be:

$$
Y=[10,12,14,30,32,34]
$$

These are numerical values, not categories.

Therefore, Gini impurity and entropy are not suitable criteria here.

Instead, regression trees commonly use **Mean Squared Error (MSE) or Sum of Squared Errors (SSE)** to evaluate splits.

### **A. Leaf prediction (mean)**

First, understand what a leaf node does.

A leaf node is the final node of a decision tree. It produces the prediction.

For regression, the prediction is generally the average of all target values inside that leaf.

Formula:

$$
\hat y_{\text{leaf}}=\frac{1}{n}\sum_{i=1}^{n}y_i
$$

Suppose a leaf contains these mango production values:

$$
[10,12,14]
$$

The prediction will be:

$$
\hat y_{\text{leaf}}=\frac{10+12+14}{3}
$$

$$
\boxed{\hat y_{\text{leaf}}=12}
$$

This means that whenever a new observation reaches this leaf, the tree predicts 12 kg.

### **B. Within-node squared error (SSE)**

Now, how do we measure whether the values inside a leaf are similar?

We calculate the squared differences between actual values and their mean.

$$
SSE_{\text{node}}=\sum_{i=1}^{n}(y_i-\hat y_{\text{leaf}})^2
$$

Let's calculate it:

| Actual value | Leaf prediction | Squared error |
| ------------ | --------------- | ------------- |
| 10           | 12              | 4             |
| 12           | 12              | 0             |
| 14           | 12              | 4             |
| **Total**    |                 | **8**         |

Therefore:

$$
\boxed{SSE=8}
$$

A smaller SSE means the values inside the leaf are closer to their mean.

### **C. How does a regression tree choose a split?**

Suppose we have six observations:

$$
Y=[10,12,14,30,32,34]
$$

Initially, all six observations belong to one parent node.

The mean is:

$$
\bar y=\frac{10+12+14+30+32+34}{6}=22
$$

The parent node's SSE is:

$$
SSE_{\text{parent}}= (10-22)^2+(12-22)^2+(14-22)^2
$$

$$
+(30-22)^2+(32-22)^2+(34-22)^2
$$

$$
=144+100+64+64+100+144
$$

$$
\boxed{SSE_{\text{parent}}=616}
$$

Now suppose the decision tree splits the observations into two groups.

**Before splitting**

**Parent node**

# **6 observations**

10, 12, 14, 30, 32, 34

Mean = 22

SSE = 616

**After splitting**

**Left child**

# **3**

10, 12, 14

Mean = 12

SSE = 8

**Right child**

# **3**

30, 32, 34

Mean = 32

SSE = 8

**Combined child SSE**

# **16**

8 + 8 = 16

Notice what happened:

- Parent SSE = 616.
- Left child SSE = 8.
- Right child SSE = 8.
- Combined child SSE = 16.

The split significantly reduced the error!

$$
\text{SSE reduction}=616-16
$$

$$
\boxed{600}
$$

The regression tree prefers splits that minimize the combined squared error of the resulting child nodes.

## **5. Classification vs Regression Trees**

This is particularly important for your exam.

| Concept         | Classification Tree | Regression Tree                   |
| --------------- | ------------------- | --------------------------------- |
| Target          | Categorical         | Numerical                         |
| Example         | Healthy / Diseased  | Mango production in kg            |
| Main objective  | Create pure groups  | Create groups with similar values |
| Common criteria | Gini, Entropy       | MSE, SSE                          |
| Leaf prediction | Majority class      | Mean value                        |
| Split selection | Reduce impurity     | Reduce squared error              |

## **6. Quick revision: of these concepts**

| Concept            | Remember this                        |
| ------------------ | ------------------------------------ |
| Gini impurity      | Measures class mixing                |
| Entropy            | Measures uncertainty                 |
| Information gain   | Measures reduction in entropy        |
| Impurity reduction | Measures improvement after splitting |
| Regression SSE     | Measures squared error within a node |

### 3.5 Confusion matrix and classification metrics

Use the confusion matrix and metric definitions from Lecture 19, sections 3.1–3.6. They apply to decision-tree predictions as well.

These metrics assess classification predictions; they are not the same as the impurity criterion used to choose a split.

### 3.6 Regression metrics

For regression predictions, use RMSE and $R^2$ as defined in Lecture 18, sections 3.3 and 3.5.

Lower RMSE and higher $R^2$ generally indicate better regression performance on the same evaluation dataset.

---

## 4. Controlling the Complexity of Decision Trees

### 4.1 Why fully grown trees overfit

The slides explain that repeatedly splitting a tree until all leaves are pure can create a very complex model that overfits the training data.

A **pure leaf** contains observations from only one class. If all training leaves are pure, the tree can achieve 100% training accuracy.

However, this does not mean the tree has learned a general rule. It may have memorized individual training examples, including outliers and noise.

A complex tree may create unusual small regions to classify only one or a few observations. The lecture points out a small strip predicted as class 0 around a class-0 point far to the right. Such a boundary focuses too much on an isolated point and may not represent the broader pattern.

### 4.2 Overfitting

Overfitting occurs when a model captures details specific to the training set rather than the general relationship.

For decision trees:
- a deep tree can make many detailed splits;
- it can isolate outliers;
- it may achieve perfect training accuracy;
- its test accuracy may be worse because unseen data do not follow the memorized details.

### 4.3 Pre-pruning

**Pre-pruning** means stopping tree construction early, before the tree becomes fully developed.

Possible pre-pruning criteria listed in the slides:
- limit the maximum depth of the tree;
- limit the maximum number of leaf nodes;
- require a minimum number of points in a node before allowing another split.

Pre-pruning aims to keep the tree simpler and improve generalization.

### 4.4 Post-pruning

**Post-pruning** means:
1. build a tree first;
2. then remove or collapse nodes that contain little useful information.

The lecture calls this post-pruning or simply pruning.

**Difference:**
- pre-pruning stops growth early;
- post-pruning grows the tree and simplifies it afterward.

The slides state that scikit-learn's decision-tree implementation discussed here uses pre-pruning, not post-pruning.

---

## 5. Worked Example — Decision Tree Classification: Breast Cancer

### 5.1 scikit-learn classes

The slides identify the two relevant scikit-learn classes:

```python
DecisionTreeClassifier
DecisionTreeRegressor
```

- `DecisionTreeClassifier` is used when the target is a class label.
- `DecisionTreeRegressor` is used when the target is a numerical value.

The example uses the breast-cancer dataset and demonstrates the effect of pre-pruning.

### 5.2 Loading, splitting, and fitting the data

The slide's visible code is:

```python
from sklearn.tree import DecisionTreeClassifier

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data,
    cancer.target,
    stratify=cancer.target,
    random_state=42
)

tree = DecisionTreeClassifier(random_state=0)
tree.fit(X_train, y_train)

print("Accuracy on training set: {:.3f}".format(
    tree.score(X_train, y_train)
))
print("Accuracy on test set: {:.3f}".format(
    tree.score(X_test, y_test)
))
```

Important details:
- `stratify=cancer.target` helps preserve class proportions in the training and test sets;
- `random_state=42` makes the split reproducible;
- `random_state=0` fixes the tree's internal tie-breaking behavior.

### 5.3 Fully developed tree

The default tree is allowed to grow until its leaves are pure.

The slides report:
- training accuracy is 100%;
- the tree has memorized the training labels;
- test accuracy is slightly worse than the approximately 95% accuracy of the linear models discussed previously.

The lecture warns that without a depth restriction, a decision tree can become arbitrarily deep and complex.

### 5.4 Applying pre-pruning with `max_depth`

The slides demonstrate limiting the depth:

```python
tree = DecisionTreeClassifier(max_depth=4, random_state=0)
tree.fit(X_train, y_train)

print("Accuracy on training set: {:.3f}".format(
    tree.score(X_train, y_train)
))
print("Accuracy on test set: {:.3f}".format(
    tree.score(X_test, y_test)
))
```

`max_depth=4` means that the tree cannot grow beyond the specified depth. The tree is therefore prevented from making an unlimited number of successive decisions.

The intended lesson is that restricting depth can reduce overfitting. A shallower tree may have lower training accuracy but can perform better on unseen data.

---

## 6. Analyzing Decision Trees

### 6.1 Visualizing the tree

The lecture explains that a decision tree can be visualized using `export_graphviz` from the `tree` module.

The function writes a `.dot` file. DOT is a text format for representing graphs.

The slide's code is:

```python
from sklearn.tree import export_graphviz

export_graphviz(
    tree,
    out_file="tree.dot",
    class_names=["malignant", "benign"],
    feature_names=cancer.feature_names,
    impurity=False,
    filled=True
)
```

The options shown mean:
- `tree`: the fitted decision-tree model;
- `out_file="tree.dot"`: destination DOT file;
- `class_names`: names for the two target classes;
- `feature_names`: names of the input features;
- `impurity=False`: do not display impurity in the node labels;
- `filled=True`: color nodes to reflect the majority class.

The slide notes that coloring helps show the majority class in each node and that feature/class names make the visualization easier to understand.

### 6.2 Reading a tree diagram

When reading a decision-tree visualization:
1. start at the root node;
2. read the feature test and threshold;
3. follow the branch corresponding to the condition's outcome;
4. continue until a leaf is reached;
5. read the leaf's predicted class.

A node's sample information describes how many training samples reach that node. Its class information indicates the class distribution or majority class represented there.

---

## 7. Feature Importance in Decision Trees

### 7.1 What is feature importance?

The slides identify **feature importance** as a commonly used summary of a decision tree.

Feature importance rates how useful each feature was for the decisions made by the tree.

The lecture describes each importance value as being between 0 and 1:
- 0 means the feature was not used at all;
- a larger value means the feature contributed more to the tree's decisions;
- the importances sum to 1.

$$
\boxed{\sum_{j=1}^{p} importance_j=1}
$$

A feature importance of 0.70 means that the feature accounts for 70% of the total normalized importance assigned by that tree. It does **not** mean the feature predicts the target with 70% accuracy.

### 7.2 How tree feature importance is understood

In common tree implementations, importance is based on the total reduction in node impurity contributed by splits using that feature, weighted by the number of samples reaching the nodes, and then normalized.

A feature used near the top of a tree can have substantial importance because it affects many observations. A feature that is never selected for a split has importance 0.

### 7.3 Breast-cancer example shown in the slides

The slide displays a vector of feature-importance values and a horizontal bar chart. The chart shows that a small number of features account for much of the tree's total importance, while many features have very small or zero importance.

The slide's code for printing the values is:

```python
print("Feature importances:\n{}".format(
    tree.feature_importances_
))
```

The visualization code is:

```python
def plot_feature_importances_cancer(model):
    n_features = cancer.data.shape[1]
    plt.barh(
        range(n_features),
        model.feature_importances_,
        align='center'
    )
    plt.yticks(
        np.arange(n_features),
        cancer.feature_names
    )
    plt.xlabel("Feature importance")
    plt.ylabel("Feature")

plot_feature_importances_cancer(tree)
```

The chart makes it easier to identify which features the tree relied on most.

**Caution:** Feature importance describes the behavior of this fitted tree. It does not prove that a feature causes the target, and correlated features can share or substitute for importance.

---

## 8. Decision Tree Regression — Computer Memory (RAM) Prices

### 8.1 Regression trees

The lecture explains that the usage and analysis of regression trees are similar to classification trees. The major difference is what a leaf predicts:
- classification tree: a class label;
- regression tree: a numerical target value.

### 8.2 Important limitation: no extrapolation

The slides emphasize:

**A `DecisionTreeRegressor` (and other tree-based regression models) cannot extrapolate outside the range of the training data.**

A regression tree predicts values based on the training observations in its leaves. When a new input lies beyond the training range, it is sent to an outermost leaf and receives that leaf's prediction. The model does not continue a trend beyond the observed input range.

This is important for forecasting:
- if future dates lie beyond the training dates, a tree cannot naturally extend a downward or upward trend;
- it tends to produce a constant prediction in the outer region rather than a continuing trend.

### 8.3 RAM price dataset

The example uses historical computer memory (RAM) prices:
- x-axis: date/year;
- y-axis: price of one megabyte of RAM in that year.

The lecture shows the historical price development on a logarithmic y-axis.

### 8.4 Why use a logarithmic scale?

The slide notes that the price relationship looks relatively linear when plotted logarithmically, apart from some bumps.

A logarithmic transformation compresses large values and can make an exponential trend appear approximately linear.

If $P$ is the original price, the transformed target is:

$$
z=\log(P)
$$

The model is trained to predict $z$. To return to the original price scale, apply the exponential function:

$$
\boxed{P=\exp(z)}
$$

The slides explain that this transformation does not make a difference to the DecisionTreeRegressor's split structure in the same way it helps LinearRegression, but it makes a big difference for LinearRegression because a linear model benefits from the more nearly linear transformed relationship.

### 8.5 Forecasting after the year 2000

The lecture's procedure:
1. use historical data up to the year 2000 as training data;
2. use date as the only feature;
3. compare `DecisionTreeRegressor` and `LinearRegression`;
4. transform prices using a logarithm;
5. fit both models to the transformed target;
6. predict;
7. apply the exponential map to return to the original price scale.

The slide's visible code is:

```python
from sklearn.tree import DecisionTreeRegressor

# Use historical data up to the year 2000
data_train = ram_prices[ram_prices.date < 2000]
data_test = ram_prices[ram_prices.date >= 2000]

X_train = data_train.date[:, np.newaxis]
y_train = np.log(data_train.price)

tree = DecisionTreeRegressor().fit(X_train, y_train)
linear_reg = LinearRegression().fit(X_train, y_train)

# Predict based on date
X_all = ram_prices.date[:, np.newaxis]
pred_tree = tree.predict(X_all)
pred_lr = linear_reg.predict(X_all)

# Undo log-transform
price_tree = np.exp(pred_tree)
price_lr = np.exp(pred_lr)
```

The code is transcribed from the slide's displayed workflow; depending on the pandas/scikit-learn version, modern code may need `.to_numpy()` or `.values` when constructing arrays.

### 8.6 Visual comparison and evaluation

The slides plot:
- training data;
- test data;
- decision-tree predictions;
- linear-regression predictions.

The visual comparison demonstrates the extrapolation limitation:
- the tree follows the training data within the observed period but cannot continue the trend beyond the training range;
- the linear regression model can extend its fitted line into future dates.

The lecture states that predictions are made on the whole dataset for visualization, but quantitative evaluation should consider only the test dataset.

**Why this matters:** A plot over the entire dataset is useful for seeing the model's behavior, but performance metrics must be calculated on held-out test observations to provide an honest evaluation.

---

## 9. Strengths, Weaknesses, and Parameters of Decision Trees

### 9.1 Parameters that control complexity

The slides identify three common pre-pruning parameters:

#### `max_depth`
Sets the maximum depth of the tree. A smaller maximum depth limits how many successive decisions can be made.

#### `max_leaf_nodes`
Limits the total number of leaf nodes. Fewer leaves generally mean a simpler tree.

#### `min_samples_leaf`
Sets the minimum number of training samples that must be present in a leaf. Requiring more samples per leaf discourages the tree from creating tiny leaves around individual observations.

The lecture says that usually selecting one of these pre-pruning strategies is sufficient to help prevent overfitting.

### 9.2 Strengths

The slides identify two major advantages.

**1. Easy to visualize and understand**

A small decision tree can be shown as a diagram of questions and outcomes. This makes it understandable even to non-experts.

**2. Invariant to feature scaling**

Decision trees process each feature separately and choose splits based on feature thresholds. Rescaling a feature generally does not change the ordering of observations along that feature, so the possible partitions remain the same.

Therefore, decision-tree algorithms do not require feature normalization or standardization in the way many distance-based or gradient-based models do.

They can work well when:
- features use very different numerical scales;
- some features are binary;
- other features are continuous.

### 9.3 Weaknesses

The main downside stated in the slides is that decision trees tend to overfit and provide poor generalization performance, even when pre-pruning is used.

A very deep tree can memorize training data. A very shallow tree can underfit. The model's complexity must therefore be controlled and evaluated on unseen data.

---

## 10. Lecture 20 Summary

The lecture covers:
1. **Decision tree model:** a hierarchy of if–else questions for classification and regression.
2. **Tree structure:** root, internal nodes, branches, and leaves.
3. **Animal example:** bears, hawks, penguins, and dolphins distinguished using feathers, ability to fly, and fins.
4. **Two-moons example:** 150 points total, 75 in each half-moon class; a tree divides the feature space through successive splits.
5. **Performance measures:** classification metrics (confusion matrix, precision, recall, F1, ROC, AUC) and regression metrics (RMSE, $R^2$).
6. **Complexity:** fully grown trees can create pure leaves and achieve 100% training accuracy, yet overfit.
7. **Pre-pruning:** stop growth early using depth, leaf-count, or sample-count restrictions.
8. **Post-pruning:** grow first, then remove/collapse low-value nodes.
9. **Breast-cancer classification:** scikit-learn `DecisionTreeClassifier`; the slides show unrestricted growth and a depth-4 pre-pruned model.
10. **Tree analysis:** visualize using `export_graphviz` and a DOT file.
11. **Feature importance:** values from 0 to 1 that sum to 1 and summarize how much the tree used each feature.
12. **RAM price regression:** compare DecisionTreeRegressor with LinearRegression using log-transformed prices; tree models cannot extrapolate.
13. **Strengths:** interpretable small trees and no need for feature scaling.
14. **Weakness:** tendency to overfit and generalize poorly.

---

# Cross-Lecture Comparison and Exam Revision

## 1. Linear Regression vs Ridge vs Lasso vs Decision Tree

| Model | Main idea | Complexity control | Typical benefit | Main caution |
|---|---|---|---|---|
| Linear Regression (OLS) | Linear weighted sum of features | No regularization in basic OLS | Simple, interpretable baseline | Can overfit with many/complex features |
| Ridge Regression | Linear model with L2 penalty | `alpha` controls coefficient shrinkage | Often improves generalization | Usually does not remove features completely |
| Lasso Regression | Linear model with L1 penalty | `alpha` controls shrinkage and sparsity | Can set coefficients to zero; feature selection | Too much regularization can underfit |
| Decision Tree | Hierarchy of feature-based if–else splits | `max_depth`, `max_leaf_nodes`, `min_samples_leaf` | Handles nonlinear patterns; easy to visualize | Can overfit; regression trees cannot extrapolate |

## 2. Important formulas at a glance

### Linear prediction

$$
\hat y=\mathbf{w}^{T}\mathbf{x}+b
$$

### Mean squared error

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

### Root mean squared error

$$
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
$$

### Coefficient of determination

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
$$

### Ridge objective

$$
\min_{\mathbf{w},b}
\left[
\sum_i(y_i-\mathbf{w}^{T}\mathbf{x}_i-b)^2
+\alpha\sum_jw_j^2
\right]
$$

### Lasso objective

$$
\min_{\mathbf{w},b}
\left[
\sum_i(y_i-\mathbf{w}^{T}\mathbf{x}_i-b)^2
+\alpha\sum_j|w_j|
\right]
$$

### Gini impurity

$$
Gini=1-\sum_kp_k^2
$$

### Entropy

$$
H=-\sum_kp_k\log_2p_k
$$

### Precision, recall, F1

$$
Precision=\frac{TP}{TP+FP}
$$

$$
Recall=\frac{TP}{TP+FN}
$$

$$
F1=2\frac{Precision\cdot Recall}{Precision+Recall}
$$

## 3. Common conceptual questions

**Q1. Why can LinearRegression overfit on Boston Housing?**  
Because the extended dataset has many derived features (105) relative to the number of observations (506), allowing a complex linear fit that performs very well on training data but generalizes less well to test data.

**Q2. What does Ridge do to coefficients?**  
It penalizes the sum of squared coefficients and shrinks them toward zero. A larger alpha applies stronger shrinkage.

**Q3. What makes Lasso different from Ridge?**  
Lasso uses the sum of absolute coefficient values as its penalty and can make some coefficients exactly zero. This performs automatic feature selection.

**Q4. What happens if alpha is too large?**  
The model may become too restricted and underfit.

**Q5. What happens if alpha is too small?**  
Regularization becomes weak, and the model may overfit.

**Q6. Why is 100% training accuracy not proof of a good decision tree?**  
A fully grown tree may memorize the training set. Its test accuracy can be worse because it has learned noise or isolated examples.

**Q7. What is the difference between pre-pruning and post-pruning?**  
Pre-pruning stops tree growth early. Post-pruning grows the tree first and then removes or collapses less useful parts.

**Q8. Why do decision trees not need feature scaling?**  
Their split decisions are based on feature thresholds and ordering, not distances between differently scaled features.

**Q9. Why can a regression tree not forecast a continuing trend beyond its training dates?**  
Inputs beyond the training range reach an outer leaf, whose prediction is based on training observations. The tree does not extend a line or trend beyond the observed range.

**Q10. What does feature importance sum to?**  
The normalized feature importances sum to 1.

---

# Lecture 21 — Ensemble Methods: Random Forest and Gradient Boosting Machines (GBM)

## 1. What are ensemble methods?

An **ensemble method** combines predictions from multiple machine-learning models to create a stronger overall model. The individual models are often called *base learners* or *estimators*.

The motivation is that one model may make errors on particular observations. If several models make different errors, combining their predictions can reduce the effect of those errors.

The lecture focuses on two decision-tree-based ensemble approaches:

1. **Random Forests**
2. **Gradient Boosted Decision Trees**, also called Gradient Boosting Machines (GBM)

Both can be used for classification and regression, but they build and combine trees differently.

### Why combine models?

Suppose three classifiers predict a class for the same observation:

- Tree 1 predicts class A.
- Tree 2 predicts class B.
- Tree 3 predicts class A.

A majority vote predicts class A. One tree's individual mistake may be outvoted by the other trees.

For regression, predictions can be averaged. If three models predict 10, 12, and 11, their average is:

$$
\hat y=\frac{10+12+11}{3}=11
$$

Ensembling is most useful when the models are reasonably accurate and their errors are not identical.

---

## 2. Random Forest

### 2.1 Definition

A **Random Forest** is a collection of decision trees. Each tree is made somewhat different from the others by injecting randomness during training.

The central idea is:

- each tree can learn useful patterns;
- an individual tree may overfit part of the training data;
- different trees tend to overfit in different ways;
- averaging or voting across many trees can reduce the overall overfitting.

A random forest is therefore more robust than relying on one decision tree alone.

### 2.2 How randomness is introduced

The slides identify two sources of randomness:

1. **Random selection of data points** used to build each tree.
2. **Random selection of features** considered at each split.

These mechanisms make the trees different.

### 2.3 Bootstrap sampling

To build each tree, the algorithm creates a **bootstrap sample** from the original training dataset.

If the original dataset has $n$ observations:
- draw $n$ observations at random;
- sample with replacement;
- the same observation can be selected more than once;
- some original observations will not be selected.

Because sampling is with replacement, a bootstrap dataset has the same size as the original dataset but a different composition.

The slides note that approximately one third of the original observations are missing from a particular bootstrap sample. More precisely, the expected fraction of unique observations selected is approximately:

$$
1-\left(1-\frac{1}{n}\right)^n\approx 1-e^{-1}\approx 0.632
$$

Thus the expected fraction left out is approximately:

$$
1-0.632=0.368
$$

or about 37%.

#### Slide example: bootstrap samples

Original list:

```python
['a', 'b', 'c', 'd']
```

Possible bootstrap sample 1:

```python
['b', 'd', 'd', 'c']
```

Possible bootstrap sample 2:

```python
['d', 'a', 'd', 'a']
```

Notice:
- `d` appears more than once;
- some original items are absent;
- both samples contain four draws, just like the original list.

Each tree therefore sees a slightly different training dataset.

### 2.4 Random feature selection at each split

In addition to bootstrap sampling, a random forest restricts the features considered when searching for a split.

The parameter is:

```python
max_features
```

Its effect:

- **High `max_features`:** trees consider many features at each split. They may choose similar strong features and become more alike.
- **Low `max_features`:** trees consider fewer features. Their split decisions are more varied, so trees become more different. Individual trees may need to become deeper to fit the data well.

The two sources of randomness—bootstrap samples and feature subsets—help reduce correlation between trees.

### 2.5 Number of trees: `n_estimators`

The number of trees in the forest is controlled by:

```python
n_estimators
```

For example, `n_estimators=10` asks the algorithm to build ten trees.

A larger forest generally gives a more stable estimate because predictions are combined across more trees. The lecture's rule of thumb is to build as many trees as time and memory allow.

Increasing the number of trees generally improves stability, although the benefit eventually becomes smaller and computation increases.

---

## 3. Prediction using a Random Forest

The final prediction is assembled from the predictions of all trees.

### 3.1 Regression: averaging

If there are $T$ trees and tree $t$ predicts $\hat y_t$, the forest prediction is:

$$
\boxed{\hat y_{\mathrm{forest}}=\frac{1}{T}\sum_{t=1}^{T}\hat y_t}
$$

Example:

| Tree | Predicted value |
|---|---:|
| 1 | 20 |
| 2 | 22 |
| 3 | 19 |
| 4 | 23 |

$$
\hat y=\frac{20+22+19+23}{4}=21
$$

### 3.2 Classification: soft voting

For classification, each tree can produce a probability for each class. The forest averages the class probabilities and selects the class with the highest average probability.

For class $k$:

$$
\boxed{\hat P(y=k\mid x)=\frac{1}{T}\sum_{t=1}^{T}P_t(y=k\mid x)}
$$

The predicted class is:

$$
\boxed{\hat y=\arg\max_k \hat P(y=k\mid x)}
$$

This is called **soft voting**.

Example: three trees estimate the probability of class A as 0.8, 0.6, and 0.7.

$$
\overline{P}(A)=\frac{0.8+0.6+0.7}{3}=0.7
$$

The probabilities for all classes are averaged; the class with the largest average probability is selected.

---

## 4. Objective function and performance metrics

The lecture's outline lists the same evaluation measures used for individual classifiers and regressors. The ensemble itself does not require a new evaluation metric.

### 4.1 Classification metrics

Random Forest uses the classification metrics defined in Lecture 19, sections 3.2–3.6. For their meanings and formulas, see that section.

### 4.2 Regression metrics

For regression, Random Forest uses RMSE and $R^2$, defined in Lecture 18, sections 3.3 and 3.5.

Lower RMSE and higher $R^2$ generally indicate better performance when models are evaluated on the same dataset.

---

## 5. Controlling Random Forest complexity

### 5.1 The `max_features` parameter

The slides emphasize `max_features` as a critical parameter.

- If `max_features` equals the total number of features, each split can consider all features. Trees can become quite similar because they repeatedly select the strongest features.
- If `max_features=1`, each split considers only one randomly selected feature. This makes trees more different, but an individual tree may need to grow deeper to model the data.

The general trade-off is between the strength of each tree and the diversity of the trees.

### 5.2 Other useful parameters

The lecture lists:
- `n_estimators`: number of trees;
- `max_features`: number or fraction of features considered at each split;
- `max_depth`: maximum tree depth;
- `max_leaf_nodes`: maximum number of leaves.

Pre-pruning options such as `max_depth` can restrict the individual trees. `max_leaf_nodes` can reduce the size of the trees and may also reduce memory and prediction time.

### 5.3 Common defaults stated in the slides

The lecture gives these rules of thumb:

- Classification: `max_features=sqrt(n_features)`
- Regression: `max_features=log2(n_features)`

These are useful starting points, not guarantees of optimal performance. The best values depend on the dataset and should be validated.

---

## 6. Worked Example — Random Forest on `two_moons`

The lecture applies a random forest containing five trees to the `two_moons` binary classification dataset.

The purpose is to compare:
- the decision boundary learned by each randomized tree;
- the aggregate decision boundary of the complete forest.

The trees are available through the fitted model's `estimators_` attribute in scikit-learn.

The individual trees produce different boundaries because:
- they are trained on different bootstrap samples;
- they consider different subsets of features at splits.

The forest combines the trees' predicted probabilities. The resulting boundary is generally smoother and more robust than relying on a single tree.

---

## 7. Worked Example — Breast Cancer Classification with Random Forest

The slides apply a random forest classifier to the breast-cancer binary classification dataset.

The reported result is:

<badge color="success">97% accuracy</badge>

The lecture says this is better than the linear models or a single decision tree in the comparisons being discussed, without tuning any parameters.

Possible further improvements include:
- adjusting `max_features`;
- applying pre-pruning to the individual trees;
- testing other forest sizes.

The exact training/test split and full code output are not legible in the extracted slide text, so no additional scores are assumed.

---

## 8. Feature importance in Random Forest

### 8.1 Meaning

Random forests report feature importances using the same normalized impurity-reduction measure defined for decision trees in Lecture 20, section 7.1. The values aggregate each feature's contribution across the forest's trees.

### 8.2 Breast-cancer example

The slides make several observations:

- Random Forest assigns non-zero importance to more features than the single decision tree.
- It assigns substantial importance to **worst radius**.
- It selects **worst perimeter** as the most informative feature overall.
- The randomness forces the model to consider a broader range of possible explanations.

This produces a broader picture than a single tree, which may rely heavily on a small number of features.

**Caution:** feature importance is not proof of causation. It describes how the fitted model used the features.

---

## 9. Strengths, weaknesses, and parameters of Random Forest

### Strengths

- Combines many trees and is generally more robust than one tree.
- Often provides strong performance without extensive preprocessing.
- Works with a mixture of binary and continuous features.
- Does not require feature scaling.
- Can be used for both classification and regression.
- Can estimate feature importance.

### Weaknesses / practical limitations

- A large forest can require substantial memory and computation.
- The combined model is less easy to interpret than a single small decision tree.
- Predictions may be slower than those of a single tree.
- Very high-dimensional sparse data may not be an ideal setting for tree ensembles.

### Important parameters

| Parameter | Meaning | General effect |
|---|---|---|
| `n_estimators` | Number of trees | More trees generally improve stability but cost more |
| `max_features` | Features considered at each split | Controls tree diversity |
| `max_depth` | Maximum depth of each tree | Restricts complexity |
| `max_leaf_nodes` | Maximum leaves per tree | Restricts tree size |

---

# Part II — Gradient Boosted Decision Trees (GBM)

## 10. What is Gradient Boosting?

A **Gradient Boosted Decision Tree** model is another ensemble approach. Like a random forest, it combines multiple decision trees, but the trees are built differently.

### Random Forest versus Gradient Boosting

- **Random Forest:** trees are built independently (in parallel conceptually) using randomized samples/features, then combined.
- **Gradient Boosting:** trees are built sequentially. Each new tree attempts to correct mistakes made by the ensemble built so far.

Gradient boosting is called *boosting* because weak learners are combined into a stronger learner.

Despite the phrase “regression tree” in the name Gradient Boosted Regression Tree, gradient boosting can be used for both regression and classification.

### 10.1 Weak learners

Gradient boosting commonly uses shallow decision trees, often with depths from one to five.

A shallow tree is a weak learner: it may not be highly accurate by itself, but it can correct part of the current model's errors.

Many small corrections are combined to form a powerful model.

### 10.2 Sequential learning principle

The process can be described as:

1. Start with an initial prediction.
2. Measure the current model's errors or loss gradient.
3. Fit a small tree to the information about those errors.
4. Add the new tree's contribution to the existing model.
5. Repeat for the required number of trees.

For a simplified additive model:

$$
\boxed{F_m(x)=F_{m-1}(x)+\eta h_m(x)}
$$

where:
- $F_{m-1}(x)$ is the ensemble before the new tree;
- $h_m(x)$ is the new tree's correction;
- $\eta$ is the learning rate;
- $F_m(x)$ is the updated ensemble.

In gradient boosting, the tree is fitted to a negative gradient or pseudo-residual associated with the loss function.

### 10.3 Learning rate

The `learning_rate` controls how strongly each tree contributes to correcting the previous ensemble.

- **Higher learning rate:** each tree makes a stronger correction; the model can become more complex quickly.
- **Lower learning rate:** each tree makes a smaller correction; more trees may be required to achieve comparable fit.

### 10.4 Number of trees: `n_estimators`

Increasing `n_estimators` adds more correction steps. More trees increase the model's ability to fit the training data, but can also increase overfitting if other parameters are not controlled.

### 10.5 Maximum depth

Gradient boosting usually uses shallow trees. The slides state that `max_depth` is often kept low, commonly no deeper than about five splits.

Shallow trees:
- are simpler;
- use less memory;
- make predictions faster;
- act as weak learners that contribute small improvements.

### 10.6 Randomization and pre-pruning

The lecture notes that, by default, gradient-boosted regression trees do not use the same kind of randomization as random forests. Instead, strong pre-pruning is used to keep the individual trees small.

---

## 11. Worked Example — GBM on Breast Cancer Classification

The slides demonstrate `GradientBoostingClassifier` on the breast-cancer dataset.

The default example uses:
- 100 trees;
- maximum depth 3;
- learning rate 0.1.

The slide states that the training accuracy reaches 100%, which suggests overfitting.

### How to reduce overfitting

The slides recommend two possible approaches:

1. **Stronger pre-pruning:** reduce the maximum depth of the trees.
2. **Lower learning rate:** reduce how strongly each tree corrects the previous ensemble.

A lower learning rate often needs a larger number of trees to obtain a similar fit, so the parameters should be tuned together.

### Feature importance in GBM

The slides show a feature-importance plot and state that the importance pattern is somewhat similar to that of Random Forest.

For large-scale gradient boosting problems, the slides mention the `xgboost` package as an implementation worth investigating.

---

## 12. Strengths, weaknesses, and parameters of GBM

### Strengths

- Powerful predictive model for classification and regression.
- Works without feature scaling.
- Handles mixtures of binary and continuous features.
- Uses shallow trees, which can keep individual learners compact.

### Weaknesses

- Requires careful parameter tuning.
- Can take a long time to train because trees are built sequentially.
- Can overfit if too many trees or overly complex trees are used.
- Does not work especially well on high-dimensional sparse data.

### Main parameters

| Parameter | Meaning | Effect |
|---|---|---|
| `n_estimators` | Number of boosting trees | More trees provide more correction steps and increase complexity |
| `learning_rate` | Strength of each tree's contribution | Higher values make stronger corrections; lower values make smaller corrections |
| `max_depth` | Maximum depth of each tree | Shallow trees are commonly preferred |
| `max_features` | Features considered by a split (where supported/configured) | Can add randomness and influence complexity |

---

## 13. Random Forest versus Gradient Boosting

| Property | Random Forest | Gradient Boosting |
|---|---|---|
| How trees are built | Independently | Sequentially |
| Main idea | Average/vote across diverse trees | Each tree corrects earlier errors |
| Randomness | Bootstrap samples and feature subsets | Usually less random by default |
| Individual tree depth | Can be relatively deep | Usually shallow |
| Main controls | `n_estimators`, `max_features`, tree pruning | `n_estimators`, `learning_rate`, `max_depth` |
| Training | Trees can be trained in parallel | Sequential process can be slower |
| Overfitting control | Diversity and averaging | Learning rate, shallow trees, number of estimators |

### Lecture 21 final revision points

1. Ensemble methods combine multiple models.
2. Random Forest uses many randomized decision trees.
3. Bootstrap sampling draws observations with replacement.
4. Random feature selection makes trees more diverse.
5. Regression predictions are averaged.
6. Classification can use averaged class probabilities (soft voting).
7. `n_estimators` controls the number of trees.
8. `max_features` controls how many features are considered at each split.
9. Random Forest feature importance is based on contributions to impurity reduction.
10. Gradient Boosting builds trees sequentially.
11. Each boosting tree tries to correct previous errors.
12. `learning_rate`, `n_estimators`, and `max_depth` are central GBM parameters.
13. The breast-cancer GBM example reaches 100% training accuracy, indicating likely overfitting.
14. Stronger pre-pruning or a lower learning rate can help reduce overfitting.

---

# Lecture 22 — Kernelized Support Vector Machines (SVM)

## 1. What is a Kernelized Support Vector Machine?

A **Support Vector Machine (SVM)** is a supervised learning method used for classification and regression.

A linear SVM separates classes using a hyperplane. A **kernelized SVM** extends this idea so that the model can learn more complex, nonlinear decision boundaries.

The key idea is to represent data in a higher-dimensional feature space, where a linear separator may be possible even when the original data cannot be separated by a straight line.

---

## 2. Principle: linear models and nonlinear features

### 2.1 Why a linear model can be limiting

In a low-dimensional feature space, a linear classifier can only create a line (in two dimensions) or a hyperplane (in higher dimensions).

Some datasets have curved or more complicated class structures. A straight line may not separate the classes effectively.

One approach is to add new features:
- polynomial features;
- squared features;
- interaction terms between original features.

This lets a linear model operate on a richer representation.

### 2.2 Slide example: adding a squared feature

The slides consider a synthetic two-feature dataset. Originally, each observation is represented by:

$$
(x_0,x_1)
$$

A new feature is added:

$$
x_2=x_1^2
$$

The observation is now represented in three dimensions:

$$
\boxed{(x_0,x_1,x_1^2)}
$$

In the expanded three-dimensional space, the two classes can be separated by a plane.

However, when this plane is viewed in the original two-dimensional feature space, the boundary is no longer a straight line. It appears curved (the slides describe an ellipse-like boundary).

This illustrates an important principle:

> A model that is linear in an expanded feature space can represent a nonlinear boundary in the original feature space.

### 2.3 General polynomial feature expansion

For two original features $x_1,x_2$, a polynomial expansion might include:

$$
x_1,\ x_2,\ x_1^2,\ x_1x_2,\ x_2^2,\ldots
$$

A linear model on these expanded features has the form:

$$
f(x)=w_0+w_1x_1+w_2x_2+w_3x_1^2+w_4x_1x_2+w_5x_2^2
$$

This is linear in the coefficients $w_j$, but nonlinear in the original input variables.

The difficulty is that explicitly creating every possible feature can become computationally expensive, especially with many original features.

---

## 3. The Kernel Trick

### 3.1 What is the kernel trick?

The **kernel trick** allows an SVM to behave as though the data had been mapped into a higher-dimensional feature space without explicitly constructing that expanded representation.

Instead of calculating the new feature vectors directly, the algorithm calculates their inner products (scalar products) using a kernel function.

Let $\phi(x)$ be a mapping from the original feature space to a higher-dimensional space. A kernel computes:

$$
\boxed{K(x,z)=\phi(x)^T\phi(z)}
$$

The important point is that the algorithm can calculate $K(x,z)$ directly, without explicitly constructing $\phi(x)$ and $\phi(z)$.

This can make complex feature spaces computationally practical.

### 3.2 Polynomial kernel

A polynomial kernel represents polynomial combinations of original features up to a chosen degree.

A common form is:

$$
\boxed{K(x,z)=(\gamma x^Tz+r)^d}
$$

where:
- $d$ is the polynomial degree;
- $\gamma$ controls scaling;
- $r$ is an additive constant.

The slide explains that polynomial kernels include polynomial combinations such as products and powers of original features.

### 3.3 Radial Basis Function (RBF) / Gaussian kernel

The lecture focuses mainly on the **RBF kernel**, also called the Gaussian kernel.

$$
\boxed{K(x,z)=\exp(-\gamma\|x-z\|^2)}
$$

where:
- $x,z$ are two observations;
- $\|x-z\|^2$ is their squared Euclidean distance;
- $\gamma$ controls how quickly similarity decreases with distance.

Interpretation:
- if $x$ and $z$ are close, the kernel value is near 1;
- if they are far apart, the kernel value approaches 0;
- larger gamma makes similarity fall off more quickly.

The slides explain that the Gaussian kernel corresponds to an infinite-dimensional feature space. One intuitive interpretation is that it accounts for polynomial features of many degrees, with higher-degree contributions becoming less important.

---

## 4. Understanding SVMs and Support Vectors

### 4.1 What are support vectors?

During training, the SVM learns which training points are important for defining the decision boundary.

Usually, only a subset of training points strongly determines the boundary. These points lie near the border between classes and are called **support vectors**.

They give the Support Vector Machine its name.

### 4.2 How predictions are made

For a new observation, the SVM compares it with the support vectors using the kernel function. The learned importance/coefficients of the support vectors determine the decision score.

A common kernel SVM decision function is:

$$
\boxed{f(x)=\sum_{i\in SV}\alpha_i y_i K(x_i,x)+b}
$$

where:
- $SV$ is the set of support-vector indices;
- $x_i$ is a support vector;
- $y_i$ is its class label;
- $\alpha_i$ is its learned coefficient;
- $K(x_i,x)$ is the kernel similarity between the support vector and the new point;
- $b$ is the intercept.

For binary classification, the sign of the decision function determines the predicted class:

$$
\hat y=
\begin{cases}
+1,&f(x)\geq0\\
-1,&f(x)<0
\end{cases}
$$

The slides refer to the learned support-vector coefficients in the `dual_coef_` attribute of scikit-learn's `SVC`.

### 4.3 Decision boundary and support-vector visualization

The slides show an SVM fitted to the two-dimensional `forge` dataset:
- the black curve/line is the decision boundary;
- larger outlined points are the support vectors;
- these support vectors are the observations that help define the boundary.

![Linear SVM separating two classes with margins and support vectors](images/svm-margin.svg)

*Figure: A simplified linear SVM illustration; the outlined points are support vectors.*

The key point is that the boundary depends especially on the support vectors, not equally on every training observation.

---

## 5. Objective function and performance metrics

The lecture lists standard classification and regression metrics.

### Classification

Use the classification metrics defined in Lecture 19, sections 3.2–3.6. For SVMs, the ROC curve likewise plots TPR against FPR, and AUC summarizes the area under that curve.

### Regression

Use RMSE and $R^2$, defined in Lecture 18, sections 3.3 and 3.5.

---

## 6. Worked Example — RBF SVM on Breast Cancer Dataset

The slides apply an RBF-kernel SVM to the breast-cancer binary classification dataset.

The default settings described are:
- $C=1$;
- $\gamma=1/n_{\mathrm{features}}$.

The slides report that the model overfits and achieves only **63% test accuracy**.

The lecture emphasizes two important facts:

1. SVMs are sensitive to parameter settings.
2. SVMs are sensitive to feature scaling.

In particular, features should vary on approximately similar numerical scales. If some features have values that are much larger than others, distance calculations can be dominated by the large-scale features.

---

## 7. Analyzing feature ranges

The slides plot the minimum and maximum values of each breast-cancer feature using a logarithmic scale.

The plot shows that the features have very different orders of magnitude.

This is problematic for an RBF kernel because it uses Euclidean distance:

$$
\|x-z\|^2=\sum_{j=1}^{p}(x_j-z_j)^2
$$

If one feature has a much larger numerical range than another, its squared difference can dominate the total distance.

Consequently, the kernel may treat observations as similar or dissimilar mainly according to the large-scale features.

---

## 8. Preprocessing data for SVMs

### 8.1 Min-Max scaling

The slides recommend scaling each feature so that all features are approximately on the same scale. A common approach is to map each feature to the interval [0,1] using `MinMaxScaler`.

For feature $j$:

$$
\boxed{x'_{ij}=\frac{x_{ij}-x_{j,\min}}{x_{j,\max}-x_{j,\min}}}
$$

where:
- $x_{ij}$ is the original value;
- $x_{j,\min}$ is the minimum of feature $j$;
- $x_{j,\max}$ is the maximum of feature $j$;
- $x'_{ij}$ is the scaled value.

The minimum maps to 0 and the maximum maps to 1.

**Illustrative example:** if a feature ranges from 10 to 50 and an observation has value 30:

$$
x'=\frac{30-10}{50-10}=\frac{20}{40}=0.5
$$

### 8.2 Correct preprocessing workflow

To avoid data leakage:
1. split the data into training and test sets;
2. fit the scaler using only the training data;
3. transform the training data;
4. transform the test data using the already-fitted scaler;
5. fit the SVM on scaled training data;
6. evaluate on scaled test data.

In scikit-learn, a pipeline is often the safest way to combine scaling and the estimator.

### 8.3 Result after scaling

The slides state that scaling makes a huge difference.

After scaling:
- training and test performance become quite similar;
- the model is in an underfitting regime;
- accuracy is not yet close to 100%;
- the model can be made more flexible by increasing $C$ or $\gamma$.

The slide reports that increasing $C$ improves the model significantly, resulting in **97.2% accuracy**.

The slide's key lesson is that scaling is essential before tuning an RBF SVM.

---

## 9. Tuning SVM parameters

The lecture focuses on two parameters:

1. `gamma`
2. `C`

Both affect model complexity, but in different ways.

### 9.1 Gamma

Gamma controls the width of the Gaussian/RBF kernel.

$$
K(x,z)=\exp(-\gamma\|x-z\|^2)
$$

- **Small gamma:** broad Gaussian radius; many points are considered close; the decision boundary is smooth; model complexity is low.
- **Large gamma:** narrow Gaussian radius; influence is more local; the boundary can bend around individual points; model complexity is high.

The slides describe the change from left to right in their figure as gamma increasing from 0.1 to 10:
- at low gamma, boundaries are very smooth;
- at high gamma, boundaries focus more on individual points.

### 9.2 C: regularization parameter

`C` controls the trade-off between fitting the training data and keeping the model restricted.

- **Small C:** stronger regularization; each point has limited influence; the model tolerates more training errors; boundary is simpler.
- **Large C:** weaker regularization; individual observations can have stronger influence; the model tries harder to classify training points correctly; boundary can become more complex.

The slides describe increasing C from 0.1 to 1000:
- at low C, the boundary is nearly linear and misclassified points have little influence;
- at high C, the boundary bends more to classify those points correctly.

### 9.3 Tune C and gamma together

Both parameters influence complexity:
- high gamma can create local, complex boundaries;
- high C places more emphasis on correctly classifying individual training points.

The parameters are often correlated, so they should be tuned together, commonly with cross-validation and a parameter grid.

---

## 10. SVM Regression — RAM Price Example

The lecture's regression section is titled as an SVM regression problem and uses the historical RAM price dataset. However, the detailed slide text describes a comparison between `DecisionTreeRegressor` and `LinearRegression`, rather than showing an SVM regressor implementation. This appears to be reused material from the decision-tree lecture.

The visible concepts are:

### 10.1 Historical RAM prices

- x-axis: date/year;
- y-axis: price of one megabyte of RAM;
- prices are shown on a logarithmic scale.

The slide notes that the relationship looks approximately linear when plotted on a log scale, apart from some fluctuations.

### 10.2 Log transformation

The example uses the same log transformation and inverse described in Lecture 20, section 8.4: it predicts log price, then converts predictions back to the original price scale.

The slides say that the models are trained using historical data up to 2000 and used to forecast later years. They compare a decision tree and linear regression and explain that a tree-based regressor cannot extrapolate beyond the training range.

**Important coverage note:** The extracted slide content does not provide a clear SVR formula, code, or numerical SVR result for this RAM example. The material above records what the slides actually show.

### 10.3 Multi-feature Boston Housing regression

The outline lists a multi-feature `boston_house` regression example. The extracted slides provide the section heading but no readable implementation or numerical result. No values are invented.

---

## 11. Strengths, weaknesses, and parameters of SVMs

### Strengths

- Can create complex decision boundaries, even with only a few original features.
- Works well on low-dimensional and high-dimensional datasets.
- Kernel functions allow nonlinear classification without explicitly constructing all expanded features.
- Support vectors provide a compact set of influential training observations for the decision boundary.

### Weaknesses

- Does not scale especially well with the number of samples.
- The slides say datasets up to around 10,000 samples may work well, while datasets of 100,000 or more can become challenging in runtime and memory.
- Requires careful preprocessing, particularly feature scaling.
- Requires careful tuning of parameters.
- Can be difficult to inspect and explain to non-experts.
- Kernel SVMs can be sensitive to outliers and parameter choices.

### Important parameters

| Parameter | Meaning |
|---|---|
| `C` | Regularization strength/trade-off between margin simplicity and training errors |
| `kernel` | Kernel choice, such as linear, polynomial, or RBF |
| `gamma` | RBF kernel width/sensitivity parameter |
| `degree` | Degree of the polynomial kernel (when using polynomial kernel) |

For the RBF kernel, the slides emphasize `C` and `gamma` and recommend tuning them together.

### Lecture 22 final revision points

1. Kernel SVMs extend linear SVMs to nonlinear decision boundaries.
2. Adding nonlinear features can make a linear model more flexible.
3. Adding $x_1^2$ changes a two-feature point $(x_0,x_1)$ into $(x_0,x_1,x_1^2)$.
4. A plane in expanded space can appear curved in original space.
5. The kernel trick computes inner products in expanded space without explicitly creating all expanded features.
6. Polynomial and RBF/Gaussian kernels are common.
7. Support vectors are the training observations that define the boundary.
8. The RBF kernel is $K(x,z)=\exp(-\gamma\|x-z\|^2)$.
9. Feature scaling is essential for kernel SVMs.
10. MinMaxScaler maps features to [0,1].
11. Low gamma creates smooth boundaries; high gamma creates more local, complex boundaries.
12. Low C means stronger regularization; high C means weaker regularization.
13. The breast-cancer example improves from 63% test accuracy before appropriate scaling/tuning to a reported 97.2% after scaling and increasing C.
14. SVMs can be powerful but need preprocessing and parameter tuning.

---

# Lecture 23 — Logistic Regression

## 1. What is Logistic Regression?

**Logistic Regression** is a supervised machine-learning algorithm used for classification.

Despite the word “regression” in its name, LogisticRegression is a classification algorithm. It should not be confused with LinearRegression, which predicts continuous numerical values.

Logistic regression discovers the relationship between input features (or cues) and an outcome/class.

The slides highlight its importance in:
- social sciences;
- natural sciences;
- Natural Language Processing (NLP);
- binary classification;
- multi-class classification.

In NLP, logistic regression is often used as a baseline supervised classification algorithm.

The slides also note a close relationship with neural networks: a neural network can be viewed as layers of learned transformations and logistic/sigmoid-style classifiers, although a full neural network is more general than simply stacking ordinary logistic-regression models.

### 1.1 Binary and multi-class classification

Logistic regression can classify an observation into:
- one of two classes, such as positive sentiment or negative sentiment;
- one of several classes, using multinomial logistic regression.

### 1.2 Logistic Regression and Linear SVM

The slides identify two common linear classification algorithms:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
```

- `LogisticRegression` estimates class probabilities through a logistic model.
- `LinearSVC` learns a linear support-vector classification boundary.

Both can produce linear decision boundaries, but they optimize different objective functions.

---

## 2. Principle of Logistic Regression

### 2.1 Start with a linear score

For input features $x_1,x_2,\ldots,x_p$, logistic regression first computes a linear score:

$$
\boxed{z=w_0+w_1x_1+w_2x_2+\cdots+w_px_p}
$$

In vector notation:

$$
z=\mathbf{w}^T\mathbf{x}+b
$$

This score can be any real number from negative infinity to positive infinity. It is not itself a probability.

### 2.2 Convert the score into a probability: sigmoid function

The **sigmoid function**, also called the logistic function, maps any real-valued score to a number between 0 and 1:

$$
\boxed{\sigma(z)=\frac{1}{1+e^{-z}}}
$$

The probability of the positive class is:

$$
\boxed{P(y=1\mid x)=\frac{1}{1+e^{-z}}}
$$

The probability of the negative class is:

$$
\boxed{P(y=0\mid x)=1-P(y=1\mid x)}
$$

or:

$$
P(y=0\mid x)=\frac{1}{1+e^z}
$$

The two probabilities add to one.

### 2.3 Interpreting the sigmoid

- If $z$ is a large positive number, the positive-class probability approaches 1.
- If $z$ is a large negative number, the positive-class probability approaches 0.
- If $z=0$, the probability is 0.5.

Some useful values:

| Linear score $z$ | $\sigma(z)$ | Interpretation |
|---:|---:|---|
| -2 | 0.119 | Low positive-class probability |
| -1 | 0.269 | Below 0.5 |
| 0 | 0.500 | Equal class probabilities |
| 1 | 0.731 | Above 0.5 |
| 2 | 0.881 | High positive-class probability |

![Logistic sigmoid curve mapping scores to probabilities](images/logistic-sigmoid.svg)

*Figure: The sigmoid maps any real-valued score to a probability between 0 and 1.*

### 2.4 Classification threshold

A common default decision threshold is 0.5:

$$
\hat y=
\begin{cases}
1,&P(y=1\mid x)\geq0.5\\
0,&P(y=1\mid x)<0.5
\end{cases}
$$

Because the sigmoid function is increasing, this is equivalent to classifying according to whether $z\geq0$.

The threshold can be changed depending on the relative cost of false positives and false negatives.

---

## 3. Worked Example — Sentiment Analysis

The slides use a movie-review paragraph:

> “It is hokey. There are virtually no surprises, and the writing is second rate. So why was it so enjoyable? For one thing, the cast is great. Another nice touch is the music. I was overcome with the urge to get off the couch and start dancing. It sucked me in, and it’ll do the same to you.”

The task is binary sentiment classification:
- positive sentiment (+);
- negative sentiment (-).

The goal is to decide whether a review document should be assigned to the positive or negative class.

### 3.1 Represent text as numerical features

A machine-learning model cannot directly process the meaning of a paragraph as ordinary prose. The review must be represented using numerical features.

The slides state that each review is represented by six input features:

$$
x_1,x_2,\ldots,x_6
$$

The extracted slide text does not preserve the labels for all six feature columns, but it explicitly discusses:
- the number of positive-lexicon words;
- the number of negative-lexicon words.

Examples of positive words in the review include:
- great;
- nice;
- enjoyable.

A negative lexicon might include words such as:
- hokey;
- surprises (depending on the lexicon's design);
- second rate;
- sucked.

The precise six feature definitions are not fully readable in the text extraction, so the notes do not invent the remaining feature names.

### 3.2 Weighted sum of features

Each feature is multiplied by a learned weight. The weights indicate how strongly the feature influences the sentiment score.

The slide gives:

$$
w_1=2.5,\qquad w_2=-5.0
$$

The slide text extraction splits the negative sign across lines, but explains that negative words are negatively associated with a positive sentiment decision. Thus the intended interpretation is a positive weight for positive-lexicon words and a negative weight for negative-lexicon words.

A simplified score using these two features is:

$$
z=b+2.5x_1-5.0x_2+\text{contributions from other features}
$$

where:
- $x_1$ represents positive-lexicon evidence;
- $x_2$ represents negative-lexicon evidence;
- $b$ is the intercept.

The positive coefficient means more positive words increase the positive sentiment score. The negative coefficient means more negative words decrease it.

The slides state that the negative-word weight has a magnitude about twice that of the positive-word weight:

$$
\frac{|{-5.0}|}{2.5}=2
$$

This means, within the model's feature scaling, negative-word evidence has approximately twice the coefficient magnitude of positive-word evidence.

### 3.3 Convert score to sentiment probability

After calculating the score $z$, logistic regression applies the sigmoid function:

$$
P(+\mid x)=\frac{1}{1+e^{-z}}
$$

$$
P(-\mid x)=1-P(+\mid x)
$$

The class with the larger probability is selected (under the usual 0.5 threshold for binary classification).

#### Illustrative calculation

Suppose, only for demonstration, the linear score is $z=1.5$.

$$
P(+\mid x)=\frac{1}{1+e^{-1.5}}\approx0.818
$$

$$
P(-\mid x)=1-0.818=0.182
$$

The model would classify the review as positive at a 0.5 threshold.

This numerical example illustrates the sigmoid calculation; it is not a reported probability from the slide.

---

## 4. Objective Function and Performance Metrics

The lecture lists the classification metrics defined in Lecture 19, sections 3.1–3.6; those definitions apply to logistic regression as well. Its outline also lists RMSE and $R^2$ (defined in Lecture 18, sections 3.3 and 3.5), but these are regression metrics rather than the usual measures for logistic classification.

---

## 5. Worked Example — Logistic Regression on Breast Cancer (Binary Classification)

The slides apply `LogisticRegression` to the breast-cancer dataset.

### 5.1 Default C value

The default regularization parameter in the slide example is:

$$
C=1
$$

The lecture reports approximately:

- 95% training accuracy;
- 95% test accuracy.

The training and test scores are very close. The slides suggest that this may indicate underfitting: the model may be too restricted to capture all useful patterns.

A close training/test score gap alone does not prove underfitting, but the lecture uses it as a reason to try a more flexible model.

### 5.2 Increasing C to 100

The slides then use:

$$
C=100
$$

The reported observation is:
- training accuracy increases;
- test accuracy also increases slightly.

This supports the idea that allowing a more flexible model improves performance on this dataset.

### 5.3 Decreasing C to 0.01

The slides also examine:

$$
C=0.01
$$

This is a more strongly regularized model than the default $C=1$. A smaller C puts more emphasis on keeping the coefficient vector small, which can make the model too restricted.

The extracted slide text does not provide readable exact accuracy values for $C=0.01$, so no values are assumed.

---

## 6. Worked Example — Logistic Regression on Iris (Multi-class Classification)

The lecture includes a multi-class classification example using the Iris dataset.

The Iris dataset contains three flower classes:
- Setosa;
- Versicolor;
- Virginica.

Each observation is described using four measurements:
1. sepal length;
2. sepal width;
3. petal length;
4. petal width.

Logistic regression can be extended from two classes to multiple classes using **multinomial logistic regression**.

### 6.1 Multinomial probability model

For $K$ classes, the model can calculate a score for each class:

$$
z_k=\mathbf{w}_k^T\mathbf{x}+b_k
$$

The softmax function converts these scores into class probabilities:

$$
\boxed{P(y=k\mid x)=\frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}}}
$$

The probabilities sum to one:

$$
\sum_{k=1}^{K}P(y=k\mid x)=1
$$

The predicted class is the one with the highest probability.

The slide contains the Iris section heading but no readable numerical output, so no accuracy figure is attributed to it.

---

## 7. Comparing Logistic Regression and LinearSVC

The slides apply `LogisticRegression` and `LinearSVC` to the synthetic `forge` dataset and visualize their decision boundaries.

### 7.1 Similarities

- Both are linear classification algorithms.
- Both can produce a straight-line decision boundary in a two-feature plot.
- Both use regularization by default in the slide's discussion.
- Both can perform similarly on some datasets.

### 7.2 Results on the `forge` dataset

The slides report:
- the two models find similar decision boundaries;
- both misclassify two points.

The slide explicitly says both models use L2 regularization by default, in a way similar to Ridge regression's coefficient penalty.

### 7.3 Important distinction

Logistic regression models class probabilities and is commonly trained using logistic/cross-entropy loss with regularization.

LinearSVC uses a support-vector objective based on hinge loss and margin maximization. It does not provide class probabilities by default in the same direct way as LogisticRegression.

---

## 8. Tuning Logistic Regression Parameters

### 8.1 The C parameter

The slides identify `C` as the trade-off parameter controlling regularization strength in both `LogisticRegression` and `LinearSVC`.

The relationship is inverse:

$$
\boxed{\text{Large }C\Rightarrow\text{less regularization}}
$$

$$
\boxed{\text{Small }C\Rightarrow\text{more regularization}}
$$

### 8.2 Small C

When C is small:
- the coefficient vector is encouraged to remain close to zero;
- the model is more restricted;
- it tends to focus on the majority pattern of the data;
- individual observations have less influence;
- the decision boundary is generally simpler.

### 8.3 Large C

When C is large:
- the regularization penalty is weaker;
- the model tries harder to classify training observations correctly;
- individual points have more influence;
- the boundary can become more flexible;
- overfitting becomes more possible.

### 8.4 Effect on individual data points

The slides emphasize that low C encourages the model to adjust to the majority of points, while high C places more emphasis on correctly classifying individual observations.

This is why a high C may cause a decision boundary to bend to accommodate points that would otherwise be misclassified.

### 8.5 C and Ridge regularization

Ridge regression uses an L2 penalty on coefficients. Logistic regression and LinearSVC also commonly use L2 regularization, but their loss functions are designed for classification.

The conceptual similarity is coefficient shrinkage:
- stronger regularization discourages large coefficients;
- weaker regularization allows larger coefficients and more flexible fits.

---

## 9. Regression sections in Lecture 23: important slide inconsistency

The final sections of the uploaded Lecture 23 deck are headed:
- “Logistic Regression — Regression Problem”;
- RAM prices, single feature;
- Boston house price, multiple features;
- strengths, weaknesses, and parameters.

However, the body text in the RAM section discusses:
- `DecisionTreeRegressor`;
- `LinearRegression`;
- inability of tree models to extrapolate;
- log-transforming RAM prices;
- undoing the log transform with the exponential function.

This is material from a tree-regression example and is not a logistic-regression method. Logistic regression is a classification algorithm and is not used to predict continuous RAM prices or house prices in the standard form discussed in the lecture.

### 9.1 RAM price example actually described in the slides

The slides describe historical RAM prices:
- date/year as the input feature;
- price per megabyte as the target;
- a logarithmic y-axis.

The log transformation and its inverse are the same as those described in Lecture 20, section 8.4.

The visible code/results are not preserved in the extracted slide text. The slides say that predictions are visualized over the whole dataset, but quantitative evaluation should use the test data only.

### 9.2 Boston house price multi-feature section

The slide includes a Boston house price regression heading, but no readable method, equation, code, or numerical output.

### 9.3 Strengths and weaknesses slide

The final slide text says:

> “Kernelized support vector machines are powerful models and perform well on a variety of datasets.”

This is clearly SVM-related text carried over from the preceding lecture, not a meaningful list of logistic-regression strengths and weaknesses.

Therefore, the final regression and strengths/weaknesses sections of Lecture 23 appear to contain reused or mismatched slide content. They are recorded here so the deck's topics are not silently omitted, but they should not be treated as evidence that logistic regression is a regression-tree or SVM method.

---

## 10. Strengths and limitations of Logistic Regression

The lecture deck does not provide a reliable detailed strengths/weaknesses list for logistic regression; the final slide appears to contain copied SVM text. The following are standard properties of logistic regression that help complete the topic.

### Strengths

- Simple and relatively fast to train.
- Produces interpretable coefficients.
- Can estimate class probabilities.
- Works well as a baseline classifier.
- Supports binary and multi-class classification.
- Regularization can help control overfitting.
- Linear decision boundaries can be effective when the classes are approximately linearly separable in the feature representation.

### Limitations

- A basic logistic model learns a linear decision boundary in the input feature space.
- Complex nonlinear patterns may require feature engineering or a more flexible model.
- Strongly correlated features can make coefficient interpretation less stable.
- Performance can be affected by class imbalance and poor feature representation.
- The probability estimates and decision threshold should be checked for the application.

### Main scikit-learn parameters worth knowing

| Parameter | Purpose |
|---|---|
| `C` | Inverse regularization strength; smaller C means stronger regularization |
| `penalty` | Type of regularization, such as L1 or L2 where supported |
| `solver` | Optimization algorithm |
| `max_iter` | Maximum number of solver iterations |
| `multi_class` | Multi-class handling option in versions where applicable |

---

# Cross-Lecture Comparison — Lectures 21, 22, and 23

## 1. Random Forest vs Gradient Boosting vs Kernel SVM vs Logistic Regression

| Model | Main mechanism | Nonlinear capability | Main parameters |
|---|---|---|---|
| Random Forest | Average/vote across randomized trees | Yes | `n_estimators`, `max_features`, `max_depth` |
| Gradient Boosting | Sequential trees correct earlier errors | Yes | `n_estimators`, `learning_rate`, `max_depth` |
| Kernel SVM | Kernel similarity and support vectors | Yes, with nonlinear kernels | `C`, `gamma`, `kernel` |
| Logistic Regression | Linear score transformed into probabilities | Linear by default; nonlinear features can be added | `C`, `penalty`, `solver`, `max_iter` |
| LinearSVC | Linear maximum-margin classifier | Linear by default | `C` |

## 2. Key equations

### Random Forest regression prediction

$$
\hat y=\frac{1}{T}\sum_{t=1}^{T}\hat y_t
$$

### Random Forest class probability

$$
\hat P(y=k\mid x)=\frac{1}{T}\sum_{t=1}^{T}P_t(y=k\mid x)
$$

### Gradient Boosting additive update

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x)
$$

### Polynomial kernel

$$
K(x,z)=(\gamma x^Tz+r)^d
$$

### RBF kernel

$$
K(x,z)=e^{-\gamma\|x-z\|^2}
$$

### SVM decision function

$$
f(x)=\sum_{i\in SV}\alpha_i y_iK(x_i,x)+b
$$

### Min-Max scaling

$$
x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}}
$$

### Logistic regression linear score

$$
z=\mathbf{w}^T\mathbf{x}+b
$$

### Sigmoid probability

$$
P(y=1\mid x)=\frac{1}{1+e^{-z}}
$$

### Multinomial softmax

$$
P(y=k\mid x)=\frac{e^{z_k}}{\sum_j e^{z_j}}
$$

### Precision, recall, F1

$$
Precision=\frac{TP}{TP+FP}
$$

$$
Recall=\frac{TP}{TP+FN}
$$

$$
F1=2\frac{Precision\cdot Recall}{Precision+Recall}
$$

## 3. Important parameter relationships

| Parameter change | General effect |
|---|---|
| More Random Forest trees | More stable averaging; greater computation |
| Lower Random Forest `max_features` | More tree diversity; individual trees may be weaker |
| More GBM trees | More correction steps; may increase overfitting |
| Higher GBM learning rate | Each tree has a stronger effect; complexity grows faster |
| Higher SVM gamma | More local influence and more complex boundaries |
| Lower SVM gamma | Smoother, simpler boundaries |
| Higher SVM C | Less regularization; training points have more influence |
| Lower SVM C | More regularization; simpler boundary |
| Higher Logistic Regression C | Less regularization |
| Lower Logistic Regression C | More regularization |

## 4. Exam-style conceptual questions

**Q1. What is an ensemble method?**  
A method that combines several machine-learning models to create a stronger and often more robust predictor.

**Q2. What makes Random Forest trees different?**  
Bootstrap sampling of observations and random selection of features at each split.

**Q3. What is bootstrap sampling?**  
Drawing a dataset of the same size as the original by sampling observations with replacement.

**Q4. How does Random Forest make a regression prediction?**  
It averages the numerical predictions of its trees.

**Q5. How does Random Forest make a classification prediction?**  
It can average the class probabilities from all trees and choose the class with the largest average probability.

**Q6. What is the main difference between Random Forest and Gradient Boosting?**  
Random Forest trees are built independently and combined; Gradient Boosting builds trees sequentially, with each tree correcting previous errors.

**Q7. What does learning rate do in GBM?**  
It controls how strongly each new tree contributes to the ensemble.

**Q8. What is the kernel trick?**  
A way to calculate inner products in an expanded feature space without explicitly constructing all expanded features.

**Q9. What are support vectors?**  
Training points that are especially important for defining the SVM decision boundary.

**Q10. Why must data be scaled before an RBF SVM?**  
Because the RBF kernel uses distances, and features with large numerical ranges can dominate those distances.

**Q11. What happens when gamma is increased?**  
The RBF influence becomes more local and the decision boundary can become more complex.

**Q12. What happens when C is increased in SVM and Logistic Regression?**  
Regularization becomes weaker, so the model places more emphasis on fitting the training observations.

**Q13. Why is Logistic Regression a classification algorithm despite its name?**  
It maps a linear score to class probabilities and assigns class labels.

**Q14. What does the sigmoid function do?**  
It converts any real-valued score into a number between 0 and 1 that can be interpreted as a binary class probability.

**Q15. How does multinomial logistic regression handle more than two classes?**  
It calculates a score for each class and uses the softmax function to convert scores into class probabilities.

**Q16. What is the difference between Logistic Regression and LinearSVC?**  
Logistic Regression models probabilities using logistic loss; LinearSVC uses a maximum-margin hinge-loss objective.

---

# Lecture 24: Unsupervised Learning and Preprocessing

## Lecture overview

This lecture introduces unsupervised learning, its two broad types, the
difficulty of evaluating an unsupervised model, and the importance of
preprocessing features before applying machine-learning algorithms. It
then demonstrates scaling with scikit-learn and shows how scaling
affects a Support Vector Machine (SVM) classifier.

### Connection with the previous lecture

The preceding material covered neural networks/deep learning, objective
or performance functions, optimizers such as RMSprop and Adam, loss
functions such as binary and categorical cross-entropy, and evaluation
measures. Classification topics included confusion matrices, precision,
recall, F1-score, ROC and AUC, with breast-cancer binary classification
and Iris multiclass classification examples. Regression topics included
RMSE and $R^2$, with examples involving computer-memory (RAM) prices
and Boston house prices. Linear Regression, Linear SVM, SVM parameter
tuning, model strengths, weaknesses and parameters were also reviewed.

## 1. Unsupervised Learning

### Definition

Unsupervised learning is a family of machine-learning algorithms in
which the training data has **no known target output or labels**. There
is no teacher providing the correct answer for each input. The algorithm
receives input data and attempts to discover useful structure, patterns,
relationships or representations within it.

In supervised learning, examples are provided as input-output pairs
$(X,y)$. In unsupervised learning, the algorithm is given $X$ only.

-   **Supervised learning:** learn a mapping from input features to
    known labels or values.
-   **Unsupervised learning:** explore the input data to find structure
    without known target labels.

### Simple example

Suppose a shop has customer records containing age, monthly income and
spending amount, but no customer-category labels. An unsupervised
algorithm may discover groups such as high-spending customers,
budget-conscious customers and occasional customers. These group names
are interpreted by a person after examining the discovered groups; they
were not supplied as training labels.

### General notation

Let the dataset be:

$$
X={x_1,x_2,\ldots,x_n}
$$

where each $x_i$ is a data sample described by features. An unsupervised
algorithm learns a structure or transformation from $X$, rather than
learning from known target values $y_i$.

**Key point:** absence of labels does not mean absence of learning. It
means that the algorithm must find patterns without being told the
correct output.

## 2. Types of Unsupervised Learning

The slides identify two commonly used kinds:

1.  Unsupervised transformations of the dataset.
2.  Clustering.

### 2.1 Unsupervised transformations of a dataset

A transformation algorithm creates a new representation of the original
data. The new representation may be easier for humans to understand or
more suitable for another machine-learning algorithm.

The purpose is not necessarily to group samples. Instead, it changes how
the data is represented while attempting to preserve useful information.

#### A. Dimensionality reduction

Dimensionality reduction converts data with many features into a
representation with fewer features while retaining its most important
characteristics.

For example, a dataset may contain 30 measurements for each patient. A
dimensionality-reduction technique may represent each patient using only
two new features. This makes the data easier to visualize and can reduce
computational complexity.

If the original data has (d) features and the reduced data has (k)
features, then:

$$
k<d
$$

For example:

$$
30\text{ features}\longrightarrow 2\text{ components}
$$

A common application is reducing data to two dimensions so it can be
displayed in a 2D scatter plot.

**Why is it useful?** - Makes high-dimensional data easier to
visualize. - Can remove redundant information. - May reduce noise. - Can
make later processing more efficient. - Provides a compact
representation of the data.

#### B. Finding components or topics in data

Another use of unsupervised transformations is discovering the
components or themes that make up the data.

**Slide example: Topic extraction from text documents**

Imagine a collection of social-media posts or news articles. The
documents are not labeled with their topics. An algorithm can examine
word patterns and discover recurring themes, such as: - Elections. - Gun
control. - Pop stars.

It can also estimate which topics appear in each document. This can help
track public discussion and identify themes across large collections of
text.

The topics are discovered from the data; they are not necessarily given
to the algorithm in advance.

### 2.2 Clustering

Clustering algorithms divide data into distinct groups, called
**clusters**, so that items within a group are similar to one another.

The objective is to discover natural groupings in the data.

#### Slide example: Grouping photographs by person

Consider a social-media website where a user uploads many photographs.
The website wants to organize photographs showing the same person
together.

However: - The website does not know which face belongs to which
person. - It does not know how many different people appear in the
collection. - There are no labels identifying the people.

A clustering approach can: 1. Detect or extract faces from the
photographs. 2. Represent each face using measurable features. 3.
Compare the face representations. 4. Group similar faces into clusters.
5. Present each cluster as a possible set of photographs of the same
person.

The algorithm does not initially know the identity of the person. It
only groups faces based on similarity. A person may then interpret or
label the groups.

### Transformation vs. clustering

  -----------------------------------------------------------------------
  Dataset transformation              Clustering
  ----------------------------------- -----------------------------------
  Changes the representation of data. Divides data into groups.

  May reduce the number of features.  Finds similar samples.

  Example: PCA for dimensionality     Example: grouping similar faces.
  reduction.                          

  Output is a transformed             Output is cluster membership or
  representation.                     groups.
  -----------------------------------------------------------------------

## 3. Challenges in Unsupervised Learning

### Main challenge: evaluating whether the result is useful

A major challenge in unsupervised learning is deciding whether the
algorithm has learned something meaningful.

In supervised learning, the correct labels or target values are
available. Predictions can be compared with these known answers using
metrics such as accuracy or RMSE.

In unsupervised learning, the data usually has no label information.
Therefore, the correct output is not known in advance.

For example, if an algorithm divides customers into four clusters, there
may be no pre-existing correct answer stating that exactly four clusters
should exist. The data scientist must judge whether the groups are
useful and meaningful.

### Why is evaluation difficult?

-   There may be no ground-truth labels.
-   Different algorithms may discover different groupings.
-   A mathematically neat grouping may not be practically useful.
-   The appropriate number of clusters or components may not be obvious.
-   The usefulness of a result can depend on the purpose of the
    analysis.

### Exploratory use

Because evaluation is difficult, unsupervised algorithms are often used
in an **exploratory setting**. A data scientist uses them to understand
a dataset, discover patterns and generate ideas, rather than always
using them as a direct part of a larger automatic prediction system.

**Example:** A data scientist may cluster customer records to explore
whether different customer behaviours exist. The discovered groups can
then guide further investigation or business decisions.

## 4. Preprocessing and Scaling

### 4.1 What is preprocessing?

Preprocessing means preparing raw data so that it is in a suitable form
for a machine-learning algorithm.

One important preprocessing operation is **feature scaling**. It adjusts
the numerical range or statistical scale of features so that features
with large numerical values do not dominate features with smaller values
merely because of their units or magnitudes.

The slides emphasize that **Neural Networks and Support Vector Machines
(SVMs) are sensitive to feature scaling**.

### Why scaling matters

Suppose a dataset has two features:

-   Feature 1: values between 10 and 15.
-   Feature 2: values between approximately 1 and 9.

The two features are measured on different numerical ranges. Some
algorithms use distances, dot products or optimization procedures that
can be affected by these differences.

For example, in a distance-based calculation:

$$
d(x,z)=\sqrt{(x_1-z_1)^2+(x_2-z_2)^2}
$$

a feature with a much larger numerical range can contribute much more to
the distance. Scaling helps put features on comparable scales.

**Important:** scaling changes numerical representation; it does not
create new labels or change the meaning of the target variable.

### 4.2 StandardScaler

`StandardScaler` standardizes each feature so that it has a mean of
approximately 0 and a variance of approximately 1, using statistics
learned from the training data.

#### Equation

For a feature $x$:

$$
z=\frac{x-\mu}{\sigma}
$$

where: - $x$ = original feature value. - $\mu$ = mean of that
feature. - $\sigma$ = standard deviation of that feature. - $z$
= standardized value.

The transformation subtracts the mean and divides by the standard
deviation.

#### Example

Suppose a feature has:

$$
\mu=50,\qquad \sigma=10
$$

For an observation $x=70$:

$$
z=\frac{70-50}{10}=2
$$

The standardized value is 2, meaning that the observation is two
standard deviations above the mean.

#### Important properties

-   Mean becomes approximately 0.
-   Variance becomes approximately 1.
-   Features are brought to a comparable statistical scale.
-   It does **not** force values into a fixed minimum and maximum range
    such as 0 to 1.
-   It can be affected by outliers because the mean and standard
    deviation are sensitive to extreme values.

### 4.3 RobustScaler

`RobustScaler` also scales features, but it uses the **median and
quartiles** rather than the mean and variance.

It is useful when data contains outliers.

#### Equation

A common robust-scaling transformation is:

$$
x_{\text{scaled}}=
\frac{x-\text{Median}(X)}{Q_3-Q_1}
$$

where: - $Q_1$ = first quartile (25th percentile). - $Q_3$ = third
quartile (75th percentile). - $Q_3-Q_1$ = interquartile range (IQR).

The median is subtracted, and the result is divided by the IQR.

#### Example

Suppose:

$$
\text{Median}=50,\quad Q_1=40,\quad Q_3=60
$$

Then:

$$
IQR=60-40=20
$$

For $x=70$:

$$
x_{\text{scaled}}=\frac{70-50}{20}=1
$$

#### Why is it robust?

The median and quartiles are less affected by very unusual observations
than the mean and standard deviation. Such unusual observations are
called **outliers**. They may occur because of measurement errors or
because a value is genuinely very different from the rest.

**Use RobustScaler when:** the dataset contains important outliers and
you do not want extreme values to strongly determine the scaling
statistics.

### 4.4 MinMaxScaler

`MinMaxScaler` transforms each feature so that its minimum and maximum
training values become 0 and 1, respectively, by default.

#### Equation

$$
x_{\text{scaled}}=
\frac{x-x_{\min}}{x_{\max}-x_{\min}}
$$

where: - $x$ = original value. - $x_{\min}$ = minimum value of
the feature. - $x_{\max}$ = maximum value of the feature.

#### Example

Suppose the feature values range from 10 to 50, and an observation is
30.

$$
x_{\text{scaled}}=\frac{30-10}{50-10}
=\frac{20}{40}=0.5
$$

The transformed value is 0.5.

#### Properties

-   The training minimum maps to 0.
-   The training maximum maps to 1.
-   Values between the training minimum and maximum map between 0 and 1.
-   It provides a fixed range, unlike StandardScaler.
-   It is sensitive to outliers: an extreme minimum or maximum can
    compress most other values into a small interval.
-   Test values may fall outside 0 to 1 if they are outside the training
    range. This is expected when the scaler is applied to new data.

### Comparison of the three scalers

  -----------------------------------------------------------------------
  Scaler            Uses              Main result       Outlier
                                                        sensitivity
  ----------------- ----------------- ----------------- -----------------
  StandardScaler    Mean and standard Mean 0, variance  Sensitive
                    deviation         1                 

  RobustScaler      Median and IQR    Robustly centered Less sensitive
                                      and scaled data   

  MinMaxScaler      Minimum and       Usually range 0   Sensitive
                    maximum           to 1              
  -----------------------------------------------------------------------

### Which scaler should be used?

-   Use **StandardScaler** when features should have comparable variance
    and extreme outliers are not a major concern.
-   Use **RobustScaler** when substantial outliers may distort mean- and
    variance-based scaling.
-   Use **MinMaxScaler** when a bounded feature range such as 0 to 1 is
    desired.

There is no single scaler that is best for every dataset. The choice
depends on the data and algorithm.

## 5. Applying Data Transforms: Breast Cancer Dataset

The lecture demonstrates preprocessing using the scikit-learn Breast
Cancer dataset.

### 5.1 Dataset information

The dataset contains: - 569 data samples. - 30 measurements (features)
for each sample. - A classification target.

The data is split into: - 426 training samples. - 143 test samples.

The split shown in the slide uses `random_state=1`.

### 5.2 Load and split the dataset

``` python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

cancer = load_breast_cancer()

X_train, X_test, y_train, y_test = train_test_split(
    cancer.data,
    cancer.target,
    random_state=1
)

print(X_train.shape)
print(X_test.shape)
```

Expected shapes:

``` text
(426, 30)
(143, 30)
```

**Understanding the shapes:** - `426` = number of training samples. -
`143` = number of test samples. - `30` = number of features per sample.

`X` contains feature values, while `y` contains the corresponding target
labels.

### 5.3 Fit the scaler on training data

The slides demonstrate `MinMaxScaler`.

``` python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

scaler.fit(X_train)
```

The `fit()` method learns the minimum and maximum values for each
feature from the training set.

For each of the 30 features, the scaler stores the training minimum and
maximum needed for the transformation.

### 5.4 Transform the training data

``` python
X_train_scaled = scaler.transform(X_train)
```

The `transform()` method applies the learned scaling parameters to the
data and returns a new representation.

The shape remains:

``` text
(426, 30)
```

The number of rows and columns does not change. Only the numerical
values are rescaled.

The lecture's displayed results illustrate that the minimum and maximum
of each training feature become 0 and 1, respectively, subject to the
normal numerical precision of computation.

### 5.5 Transform the test data

``` python
X_test_scaled = scaler.transform(X_test)
```

The test set must be transformed using the **same scaler fitted on the
training set**.

Do not fit a new scaler on the test set. If separate scaling statistics
were learned from the test set, the training and test data would be
represented using different scales. It would also allow information from
the test distribution to influence preprocessing.

**Correct order:**

1.  Split the data into training and test sets.
2.  Fit the scaler on `X_train`.
3.  Transform `X_train`.
4.  Transform `X_test` using the same fitted scaler.
5.  Train the model on scaled training data.
6.  Evaluate it on scaled test data.

### Why can scaled test values be outside 0 and 1?

MinMaxScaler learns its minimum and maximum from the training data. If a
test observation is smaller than the training minimum or greater than
the training maximum for a feature, its scaled value can be below 0 or
above 1.

This does not mean the transformation failed. It means that the test
observation lies outside the training range.

### Important scikit-learn methods

  -----------------------------------------------------------------------
  Method                              Purpose
  ----------------------------------- -----------------------------------
  `fit(data)`                         Learns parameters/statistics from
                                      the supplied data.

  `transform(data)`                   Applies the learned transformation.

  `fit_transform(data)`               Fits and transforms the same data
                                      in one step.
  -----------------------------------------------------------------------

For a train/test workflow, fitting on training data and transforming
both sets separately is the safe procedure.

## 6. Effect of Preprocessing on SVM (Supervised Learning)

Although scaling is a preprocessing operation, the lecture demonstrates
its effect on a **supervised** classifier: Support Vector Classification
(`SVC`).

### 6.1 SVM without scaling

The slide uses the Breast Cancer dataset and an SVM with (C=100).

``` python
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    cancer.data,
    cancer.target,
    random_state=9
)

svm = SVC(C=100)
svm.fit(X_train, y_train)

print("Test set accuracy: {:.2f}".format(
    svm.score(X_test, y_test)
))
```

The slide reports:

``` text
Test set accuracy: 0.63
```

This means that the classifier correctly predicts approximately 63% of
the test examples.

### 6.2 SVM with MinMaxScaler

Now scale the training and test features before training and evaluating
the SVM.

``` python
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

scaler = MinMaxScaler()

scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm = SVC(C=100)
svm.fit(X_train_scaled, y_train)

print("Scaled test set accuracy: {:.2f}".format(
    svm.score(X_test_scaled, y_test)
))
```

The slide reports:

``` text
Scaled test set accuracy: 0.97
```

### 6.3 Interpretation of the result

  Experiment                         Test accuracy
  -------------------------------- ---------------
  SVM on original, unscaled data        0.63 (63%)
  SVM on MinMax-scaled data             0.97 (97%)

The difference is:

$$
0.97-0.63=0.34
$$

That is an improvement of 34 percentage points in the reported test
accuracy.

The example shows that feature scaling can have a very significant
effect on SVM performance. SVMs rely on geometric relationships and
feature magnitudes, so features with different ranges can affect the
learned decision boundary.

**Main lesson:** even though scaling is mathematically straightforward,
it is important to use appropriate preprocessing before training
sensitive algorithms. The slides recommend using scikit-learn's tested
scaling mechanisms instead of unnecessarily reimplementing them.

> The reported scores are the results shown in the lecture's particular
> train/test split and configuration. They are not guaranteed scores for
> every split or dataset.

### Lecture 24 summary

-   Unsupervised learning works without known target labels.
-   Its two broad types are dataset transformations and clustering.
-   Dimensionality reduction creates a lower-dimensional representation.
-   Clustering groups similar data items.
-   Evaluation is difficult because there may be no correct labels.
-   Neural Networks and SVMs can be sensitive to feature scales.
-   StandardScaler uses mean and standard deviation.
-   RobustScaler uses median and quartiles.
-   MinMaxScaler maps training feature ranges to 0--1 by default.
-   Fit preprocessing on training data, then transform both training and
    test data.
-   The lecture's SVM example reports accuracy increasing from 0.63 to
    0.97 after MinMax scaling.

------------------------------------------------------------------------

# Lecture 26: Principal Component Analysis (PCA)

## Lecture overview

This lecture introduces Principal Component Analysis (PCA), an
unsupervised transformation used for visualization, dimensionality
reduction and feature extraction. It explains how PCA rotates data into
directions of maximum variance, how principal components are selected,
and how PCA is applied to the Breast Cancer and face-image datasets.

## 1. Motivation for Unsupervised Transformations

Unsupervised transformations can be useful for several reasons.

### 1.1 Visualization

Real-world datasets can contain many features. Humans cannot directly
visualize data with dozens or hundreds of dimensions.

A transformation can reduce the data to two dimensions, allowing it to
be shown as a scatter plot.

For example, a dataset with 30 features can be transformed into two
principal components. Each sample can then be displayed as a point on a
2D graph.

### 1.2 Compressing the data

A dataset may contain many features, some of which are redundant or less
informative. A lower-dimensional representation can store much of the
important variation using fewer numbers.

For example:

$$
1000\text{ original features}\longrightarrow100\text{ extracted features}
$$

This can reduce storage and computational requirements.

### 1.3 Finding a more informative representation

The original features are not always the best representation for
analysis. A transformation may combine the original features into new
features that capture useful patterns more effectively.

### Common unsupervised transformation algorithms mentioned in the slides

  -----------------------------------------------------------------------
  Algorithm                           Main use described in the slides
  ----------------------------------- -----------------------------------
  Principal Component Analysis (PCA)  Visualization and feature
                                      extraction

  Non-negative Matrix Factorization   Commonly used for feature
  (NMF)                               extraction

  t-SNE                               Commonly used for visualization
                                      with 2D scatter plots
  -----------------------------------------------------------------------

PCA is the main topic of this lecture.

## 2. What is Principal Component Analysis?

**Principal Component Analysis (PCA)** is an unsupervised method that
rotates a dataset so that the new features (principal components) are
statistically uncorrelated.

After this rotation, PCA can retain only a subset of the new features
according to how much of the data's variation they explain.

In simple words, PCA: 1. Examines the variation in the dataset. 2. Finds
the direction with the greatest variance. 3. Finds further directions
that are orthogonal to the previous directions. 4. Represents the data
using these new directions. 5. Optionally keeps only the most important
directions.

### Important terminology

-   **Feature:** An original measured variable in the dataset.
-   **Variance:** A measure of how spread out the values are.
-   **Principal component:** A new direction or feature created by PCA.
-   **First principal component (PC1):** Direction of maximum variance.
-   **Second principal component (PC2):** Direction of maximum remaining
    variance, subject to being orthogonal to PC1.
-   **Orthogonal:** At a right angle; the directions have zero dot
    product.
-   **Uncorrelated:** The new component values have zero covariance with
    one another (for distinct PCA components, under the usual
    covariance-based PCA construction).

### Why is variance important?

PCA treats directions with greater variance as directions that capture
more of the data's variation.

Suppose points form an elongated cloud. The direction along the long
axis of the cloud has greater variance than the direction across its
short axis. PCA selects the long direction as the first principal
component.

**Caution:** high variance is not automatically the same as high
predictive importance. PCA is an unsupervised method and does not use
class labels to decide which directions are useful for classification.

## 3. PCA: Geometric and Mathematical Working

### 3.1 Original data

Imagine a dataset with two features, plotted on the x-axis and y-axis.
The points form a tilted or elongated cloud.

The original axes may not align with the directions in which the data
varies most.

PCA finds new axes that better describe the variation in the data.

![PCA illustration showing the first and second principal components](images/pca-components.svg)

*Figure: PC1 follows the greatest spread in the centered data; PC2 is orthogonal and captures remaining variance.*

### 3.2 Centering the data

Before finding the principal components, PCA subtracts the mean of each
feature. This centers the data around zero.

For a feature $x$:

$$
x_{\text{centered}}=x-\mu
$$

For a data matrix $X$, the mean of each column is subtracted from that
column.

After centering, each feature has mean approximately zero.

### 3.3 First principal component

PCA finds the direction along which the data has maximum variance. This
direction is called the **first principal component (PC1)**.

It captures the largest possible amount of variation among all
one-dimensional directions through the centered data.

### 3.4 Second principal component

PCA then finds another direction that: - Captures as much of the
remaining variance as possible. - Is orthogonal (at a right angle) to
the first principal component.

In two dimensions, the second direction is perpendicular to the first.
In higher dimensions, PCA finds a sequence of mutually orthogonal
component directions.

These directions are called principal components because they represent
the main directions of variance in the data.

### 3.5 Rotation of the dataset

PCA rotates the centered dataset so that: - The first principal
component aligns with the new x-axis. - The second principal component
aligns with the new y-axis.

The data remains centered around zero.

In the transformed representation, the principal-component axes are
uncorrelated. The covariance matrix is diagonal: its off-diagonal
entries are zero (apart from numerical precision).

### 3.6 Covariance matrix

The covariance matrix describes how features vary together.

For two centered features, $X_1$ and $X_2$, covariance is:

$$
\operatorname{Cov}(X_1,X_2) = \frac{1}{n-1}
\sum_{i=1}^{n}
(x_{i1}-\bar{x}_1)(x_{i2}-\bar{x}_2)
$$

The covariance matrix for the two features is:

$$
C =
\begin{bmatrix}
\operatorname{Var}(X_1) & \operatorname{Cov}(X_1,X_2)\\
\operatorname{Cov}(X_2,X_1) & \operatorname{Var}(X_2)
\end{bmatrix}
$$

PCA finds eigenvectors of this covariance matrix. The eigenvectors
provide the principal-component directions, and the corresponding
eigenvalues describe the variance along those directions.

### 3.7 Eigenvalues and eigenvectors

The mathematical relationship is:

$$
C v=\lambda v
$$

where: - $C$ = covariance matrix. - $v$ = eigenvector (a
principal-component direction). - $\lambda$ = eigenvalue
(variance associated with that direction).

The eigenvector with the largest eigenvalue gives the first principal
component. The next-largest eigenvalue gives the second component, and
so on.

The eigenvalues are usually ordered from largest to smallest:

$$
\lambda_1\geq\lambda_2\geq\cdots\geq\lambda_d
$$

### 3.8 Explained variance

The proportion of total variance explained by component (i) is:

$$
\text{Explained Variance Ratio}_i =
\frac{\lambda_i}{\sum_{j=1}^{d}\lambda_j}
$$

For the first (k) components, the cumulative explained variance is:

$$
\text{Cumulative Explained Variance} =
\frac{\sum_{i=1}^{k}\lambda_i}
{\sum_{j=1}^{d}\lambda_j}
$$

This helps decide how many components to retain.

#### Small numerical example

Suppose the eigenvalues are:

$$
\lambda_1=6,\quad \lambda_2=3,\quad \lambda_3=1
$$

Total variance:

$$
6+3+1=10
$$

Explained variance ratios:

$$
PC1=\frac{6}{10}=60%
$$

$$
PC2=\frac{3}{10}=30%
$$

$$
PC3=\frac{1}{10}=10%
$$

Keeping the first two components retains:

$$
60%+30%=90%
$$

of the total variance. This illustrates why selecting a subset of
principal components can provide a compact representation while
preserving much of the variation.

## 4. Dimensionality Reduction and Reconstruction

### 4.1 Keeping only selected components

PCA can reduce dimensionality by retaining only some of the principal
components.

For example, if the original data has two features, PCA can retain only
PC1:

$$
2\text{ dimensions}\longrightarrow1\text{ dimension}
$$

Each original sample is then represented by a single component value
instead of two original feature values.

This is dimensionality reduction.

### 4.2 Why keep the first component?

The first principal component contains the maximum variance in the data.
If the first few components explain most of the total variance,
retaining them can preserve much of the data's structure with fewer
dimensions.

Some information is lost when components are discarded. The amount of
retained variation can be assessed through explained variance.

### 4.3 Reconstructing the data

After reducing the data, PCA can approximately reconstruct it in the
original feature space.

The process: 1. Transform the original data into principal-component
coordinates. 2. Keep only selected components. 3. Transform the reduced
representation back toward the original feature space. 4. Add the
original mean back.

When components have been discarded, the reconstructed points are
approximations. They retain the information represented by the selected
components but not the information in the discarded components.

### 4.4 Noise reduction and visualization

The slides mention two applications of this transformation: - It can
sometimes reduce noise effects by discarding components that contain
relatively little variation. - It can help visualize which part of the
information is retained by selected principal components.

**Important:** PCA does not guarantee that every low-variance component
is noise. A low-variance direction may still contain useful information
for a particular task.

## 5. PCA on the Breast Cancer Dataset for Visualization

The lecture applies PCA to the Breast Cancer dataset to create a
two-dimensional visualization.

### 5.1 Why scale before PCA?

The dataset contains 30 measurements, and the features may have
different units and numerical ranges.

If PCA is applied directly, features with larger numerical scales can
have a strong influence on the variance calculation.

Therefore, the lecture first uses `StandardScaler` so that each feature
has unit variance.

### 5.2 Standardize the data

Conceptually, each feature is transformed as:

$$
z=\frac{x-\mu}{\sigma}
$$

In scikit-learn:

``` python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cancer.data)
```

This centers each feature and scales it to unit variance.

For a proper predictive evaluation, the scaler should be fitted on
training data only and then applied to test data. The visualization
example is focused on transforming the dataset for plotting.

### 5.3 Create and apply PCA

The PCA workflow uses two main operations:

-   `fit()` learns the principal-component directions.
-   `transform()` projects the data into the principal-component
    representation.

``` python
from sklearn.decomposition import PCA

pca = PCA(n_components=2)

pca.fit(X_scaled)
X_pca = pca.transform(X_scaled)
```

Or, equivalently for the same data:

``` python
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

`n_components=2` tells PCA to retain two principal components.

### 5.4 Default PCA behaviour

The slides explain that, by default, PCA rotates and shifts the data
while retaining all principal components. To reduce dimensionality,
specify how many components should be kept when creating the PCA object.

For example:

``` python
PCA()                 # Keeps all available components by default
PCA(n_components=2)   # Keeps two components
```

### 5.5 Plot the two principal components

The two-dimensional representation can be displayed as a scatter plot.
Each point represents a patient/sample: - Horizontal axis: first
principal component. - Vertical axis: second principal component. -
Colour: class label (malignant or benign).

Illustrative plotting code:

``` python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 8))

for label, color in [(0, "red"), (1, "blue")]:
    plt.scatter(
        X_pca[cancer.target == label, 0],
        X_pca[cancer.target == label, 1],
        label=cancer.target_names[label],
        alpha=0.7
    )

plt.xlabel("First principal component")
plt.ylabel("Second principal component")
plt.legend()
plt.axis("equal")
plt.show()
```

The class labels are used to colour the points for visualization. PCA
itself does not use those labels to find the components.

### 5.6 Interpreting the scatter plot

-   Each dot is one sample.
-   Nearby points have similar coordinates in the two-component
    representation.
-   If the two classes form visibly separate regions, the first two
    components preserve some class-related structure.
-   If the classes overlap, the first two components do not fully
    separate them.

**Important distinction:** PCA is unsupervised. The class labels are
added after the transformation only to help interpret the visualization.
PCA does not select components to maximize class separation.

## 6. PCA for Feature Extraction: Face Images

The second PCA application in the lecture is feature extraction using
face images.

### 6.1 What is feature extraction?

Feature extraction transforms raw data into a new set of features that
may be better suited to analysis than the original representation.

Instead of directly using all raw measurements or pixel values, a
feature-extraction method creates a smaller or more informative
representation.

### 6.2 Why use images?

Images often contain a very large number of pixel values. A grayscale
image of height (h) and width (w) has:

$$
h\times w
$$

pixel values.

For example, an image of size (100\times100) has:

$$
100\times100=10,000
$$

pixel features.

Working directly with thousands of pixel features can be computationally
expensive and may include redundant information. PCA can extract a
smaller set of components that captures important variation among the
images.

### 6.3 Labeled Faces in the Wild (LFW) dataset

The lecture uses the **Labeled Faces in the Wild** dataset.

According to the slides, this dataset: - Contains celebrity face images
downloaded from the Internet. - Includes politicians, singers, actors
and athletes. - Contains grayscale versions of the images. - Represents
people from the early 2000s.

The purpose of the example is to use PCA to create features from face
images and then examine classification performance.

### 6.4 Load the face dataset

The slide uses `fetch_lfw_people`:

``` python
from sklearn.datasets import fetch_lfw_people

people = fetch_lfw_people(
    min_faces_per_person=20,
    resize=0.7
)

image_shape = people.images[0].shape
```

Explanation: - `min_faces_per_person=20` selects people with at least 20
available face images. - `resize=0.7` reduces the image size to 70% of
its original dimensions. - `people.images` contains the image arrays. -
`people.target` contains the numeric identity label for each image. -
`people.data` contains flattened image data suitable for
machine-learning algorithms.

A grayscale image is represented by a two-dimensional array of pixel
intensities. For a machine-learning model, it is commonly flattened into
a one-dimensional feature vector.

### 6.5 Display sample face images

The slide displays sample images in a grid. An illustrative version is:

``` python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for target, image, ax in zip(
    people.target,
    people.images,
    axes.ravel()
):
    ax.imshow(image, cmap="gray")
    ax.set_xticks(())
    ax.set_yticks(())

plt.show()
```

This lets us visually inspect examples from the dataset.

### 6.6 Limit the number of images per person

The lecture notes that the data can be skewed because some people have
many more images than others. The example limits the number of images
per person to 50.

The purpose is to prevent one person with a very large number of images
(the slide specifically mentions George W. Bush) from overwhelming the
feature extraction and classification process.

Conceptual code:

``` python
import numpy as np

mask = np.zeros(people.target.shape, dtype=bool)

for target in np.unique(people.target):
    mask[np.where(people.target == target)[0][:50]] = True

X_people = people.data[mask]
y_people = people.target[mask]
```

Explanation: - `np.unique(people.target)` finds the distinct identity
labels. - For each identity, the first 50 matching samples are
selected. - `mask` identifies which images to keep. - `X_people` stores
the selected image features. - `y_people` stores the corresponding
identity labels.

### 6.7 Scale grayscale pixel values

The slide scales grayscale values from the original range of 0--255 to
the range 0--1.

``` python
X_people = X_people / 255.
```

The formula is:

$$
x_{\text{scaled}}=\frac{x}{255}
$$

For example:

$$
\frac{128}{255}\approx0.502
$$

This places pixel values in a smaller numerical range and improves
numerical stability for the example.

## 7. Classification Without and With PCA

The lecture compares face classification using a one-nearest-neighbor
classifier before and after PCA feature extraction.

### 7.1 One-nearest-neighbor classifier (1-NN)

The lecture uses `KNeighborsClassifier` with:

``` python
KNeighborsClassifier(n_neighbors=1)
```

A one-nearest-neighbor classifier predicts the class of a new sample by
finding the single most similar training sample.

For face classification: - The input is a face image represented as a
feature vector. - The classifier compares it with the training face
vectors. - It finds the nearest training example. - It assigns the
identity label of that nearest example.

The slide notes that this classifier can, in principle, work with only a
single training example per class.

### 7.2 Classification without PCA

The lecture first applies 1-NN directly to the original face-image
feature vectors.

Illustrative code following the slide's workflow:

``` python
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X_people,
    y_people,
    stratify=y_people,
    random_state=3
)

knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)

print("Test set score: {:.2f}".format(
    knn.score(X_test, y_test)
))
```

Explanation: - `train_test_split` separates the images into training and
test sets. - `stratify=y_people` helps preserve class proportions in
both sets. - `random_state=3` makes the split reproducible. -
`n_neighbors=1` means the classifier uses the single nearest training
example. - `fit()` learns from the training images. - `score()`
evaluates accuracy on the test images.

The lecture's later comparison reports an accuracy of **26.6% without
PCA**.

### 7.3 Why can direct pixel-based classification be difficult?

A raw face image can have thousands of pixel features. Direct pixel
comparison may be affected by: - Lighting differences. - Face position
and alignment. - Expression. - Image quality. - Background and other
variations. - Redundant pixel information.

Thus, two images of the same person may have noticeably different raw
pixel values.

Feature extraction can create a more compact representation that
emphasizes major patterns of variation.

### 7.4 Classification with PCA feature extraction

The lecture then uses PCA to reduce the image feature representation
before applying 1-NN.

The PCA configuration shown uses: - `n_components=100` - `whiten=True` -
`random_state=0`

Illustrative workflow:

``` python
from sklearn.decomposition import PCA

pca = PCA(
    n_components=100,
    whiten=True,
    random_state=0
)

pca.fit(X_train)

X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)

print("X train_pca.shape: {}".format(
    X_train_pca.shape
))
```

The lecture reports that the transformed training data has **100
features**, corresponding to the first 100 principal components.

#### Meaning of the PCA parameters

-   `n_components=100`: retain 100 principal components.
-   `whiten=True`: scale the component outputs so that their variances
    are approximately equal (unit variance under the whitening
    transformation).
-   `random_state=0`: makes randomized computations reproducible where
    applicable.

The data must be split first. PCA is fitted on the training data and
then applied to the test data using the same fitted PCA object.

### 7.5 Classify using the PCA features

After transformation, use the same one-nearest-neighbor classifier:

``` python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=1)

knn.fit(X_train_pca, y_train)

print("Test set accuracy: {:.2f}".format(
    knn.score(X_test_pca, y_test)
))
```

The lecture reports:

``` text
Test set accuracy: 0.357
```

That is approximately 35.7%.

### 7.6 Compare the results

  Method                           Test accuracy reported in lecture
  ------------------------------ -----------------------------------
  1-NN without PCA                                             26.6%
  1-NN with 100 PCA components                                 35.7%

Improvement:

$$
35.7%-26.6%=9.1
$$

The accuracy improves by **9.1 percentage points**.

Relative improvement compared with the original accuracy:

$$
\frac{35.7-26.6}{26.6}\times100 \approx34.2%
$$

The lecture's conclusion is that PCA provides a better representation
for this face-classification example, improving the one-nearest-neighbor
result.

**Interpretation:** PCA reduces the original high-dimensional pixel
representation to 100 components. The resulting representation captures
major patterns of variation and, in this particular experiment, helps
the nearest-neighbor classifier perform better.

This does not mean PCA always improves classification. Its effect
depends on the dataset, the number of components, preprocessing and the
classifier.

### Lecture 26 summary

-   Unsupervised transformations can support visualization, data
    compression and more informative representations.
-   PCA is used for visualization and feature extraction.
-   PCA centers and rotates data into uncorrelated principal-component
    directions.
-   PC1 captures the maximum variance; later components capture the
    maximum remaining variance subject to orthogonality.
-   Eigenvectors determine component directions; eigenvalues indicate
    the variance captured by those directions.
-   Keeping fewer components reduces dimensionality but loses some
    information.
-   PCA can be used to visualize the Breast Cancer dataset in two
    dimensions.
-   The lecture scales features with StandardScaler before applying PCA
    to the cancer data.
-   PCA can extract features from grayscale face images in the LFW
    dataset.
-   The lecture limits the number of images per person to 50 and scales
    pixel values from 0--255 to 0--1.
-   The face example uses a 1-NN classifier before and after PCA.
-   The reported accuracy rises from 26.6% without PCA to 35.7% with 100
    PCA components.

------------------------------------------------------------------------

# Quick Revision and Formula Sheet

## Important definitions

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  Unsupervised learning               Learning patterns from data without
                                      known target labels.

  Transformation                      Creating a new representation of
                                      the data.

  Dimensionality reduction            Reducing the number of features
                                      while retaining useful information.

  Clustering                          Dividing samples into groups of
                                      similar items.

  Outlier                             An observation that is unusually
                                      different from most other
                                      observations.

  Standardization                     Rescaling using the mean and
                                      standard deviation.

  Min-Max scaling                     Mapping feature values using their
                                      minimum and maximum.

  PCA                                 A transformation that creates
                                      orthogonal, uncorrelated components
                                      ordered by variance.

  Principal component                 A direction in the data
                                      representing a principal source of
                                      variation.

  Feature extraction                  Creating new features from the
                                      original data.

  Explained variance                  The amount or proportion of data
                                      variance represented by a
                                      component.

  1-NN                                A classifier that predicts using
                                      the nearest single training sample.
  -----------------------------------------------------------------------

## Scaling equations

**StandardScaler**

$$
z=\frac{x-\mu}{\sigma}
$$

**RobustScaler**

$$
x_{\text{scaled}}=
\frac{x-\operatorname{Median}(X)}{Q_3-Q_1}
$$

**MinMaxScaler**

$$
x_{\text{scaled}}=
\frac{x-x_{\min}}{x_{\max}-x_{\min}}
$$

## PCA equations

**Centering**

$$
X_{\text{centered}}=X-\mu
$$

**Covariance**

$$
\operatorname{Cov}(X_1,X_2)= \frac{1}{n-1}
\sum_{i=1}^{n}
(x_{i1}-\bar{x}_1)(x_{i2}-\bar{x}_2)
$$

**Eigenvalue equation**

$$
Cv=\lambda v
$$

**Explained variance ratio**

$$
EVR_i=\frac{\lambda_i}{\sum_j\lambda_j}
$$

**Cumulative explained variance for (k) components**

$$
CEV_k=\frac{\sum_{i=1}^{k}\lambda_i}{\sum_{j=1}^{d}\lambda_j}
$$

## Results to remember from the slides

  Example                                   Result
  ----------------------------------------- --------------------------------------------
  Breast Cancer dataset                     569 samples, 30 features
  Breast Cancer training set                426 samples
  Breast Cancer test set                    143 samples
  SVM without scaling                       0.63 accuracy
  SVM with MinMaxScaler                     0.97 accuracy
  PCA visualization                         Breast Cancer data reduced to 2 components
  LFW face data                             Face images of celebrities
  LFW image selection                       Up to 50 images per person
  LFW pixel scaling                         0--255 to 0--1
  Face classifier without PCA               26.6% accuracy
  Face classifier with 100 PCA components   35.7% accuracy

## Common exam distinctions

### Supervised vs. unsupervised learning

  -----------------------------------------------------------------------
  Supervised                          Unsupervised
  ----------------------------------- -----------------------------------
  Uses labeled examples.              Uses data without target labels.

  Learns from input-output pairs.     Finds patterns or representations
                                      in input data.

  Can compare predictions with known  Evaluation is harder because the
  answers.                            correct output may be unknown.

  Examples: classification and        Examples: clustering and PCA.
  regression.                         
  -----------------------------------------------------------------------

### StandardScaler vs. RobustScaler vs. MinMaxScaler

-   StandardScaler: mean 0 and variance 1.
-   RobustScaler: uses median and IQR, making it less affected by
    outliers.
-   MinMaxScaler: maps training minimum and maximum to 0 and 1 by
    default.

### PCA vs. clustering

-   PCA transforms the feature space and can reduce dimensions.
-   Clustering assigns samples to groups based on similarity.
-   PCA does not itself assign class labels or clusters.

### PCA for visualization vs. feature extraction

-   **Visualization:** retain two components so that high-dimensional
    samples can be displayed on a 2D graph.
-   **Feature extraction:** retain a selected number of components (such
    as 100 in the face example) and use them as input features for
    another model.

### Important practical rule

Never fit a scaler or PCA transformation separately on the test set. Fit
the transformation on training data, then use that same fitted
transformation to transform the test data. This prevents test-set
information from influencing the learned preprocessing parameters.

------------------------------------------------------------------------
