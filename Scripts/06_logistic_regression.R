# 06_logistic_regression.R
# Fits the logistic regression baseline

library(tidyverse)
library(tidymodels)

source("04_split.R")
fit_set <- train_set   # the training rows made by 04_split.R
val_set <- valid_set   # the validation rows made by 04_split.R

dir.create("results", showWarnings = FALSE)
set.seed(3220)

# ---- Data preparation ----

drop_cols <- c("id", "is_fraud", "amount_usd", "account_balance_usd")

make_recipe <- function(extra_drop = character()) {
  recipe(fraud ~ ., data = fit_set) |>
    step_rm(all_of(c(drop_cols, extra_drop))) |>
    step_dummy(all_nominal_predictors()) |>
    step_zv(all_predictors())
}

lr_spec <- logistic_reg() |> set_engine("glm")

# ---- Scoring helpers ----

# Recall at a chosen false-alarm rate: set the cutoff so that only `fpr` of the
# legitimate validation rows score above it, then see what share of the fraud
# rows score above it too.
recall_at_fpr <- function(truth, score, fpr) {
  cutoff <- quantile(score[truth == "Legitimate"], probs = 1 - fpr)
  mean(score[truth == "Fraud"] > cutoff)
}

fit_and_score <- function(rec, label) {
  wf <- workflow() |> add_recipe(rec) |> add_model(lr_spec)
  secs <- system.time(fitted <- fit(wf, fit_set))[["elapsed"]]

  # Predicted fraud probability for each validation row. glm treats the
  # second factor level (Fraud) as the event, so .pred_Fraud is what we want.
  scored <- predict(fitted, val_set, type = "prob") |>
    bind_cols(val_set |> select(id, fraud))

  list(
    label = label, fitted = fitted, scored = scored,
    metrics = tibble(
      model          = label,
      roc_auc        = roc_auc(scored, fraud, .pred_Fraud, event_level = "second")$.estimate,
      pr_auc         = pr_auc(scored, fraud, .pred_Fraud, event_level = "second")$.estimate,
      recall_fpr_1   = recall_at_fpr(scored$fraud, scored$.pred_Fraud, 0.01),
      recall_fpr_5   = recall_at_fpr(scored$fraud, scored$.pred_Fraud, 0.05),
      fit_seconds    = secs
    )
  )
}

# ---- Fit the models ----

# Primary baseline: no possible-leakage variable.
lr <- fit_and_score(make_recipe(extra_drop = "is_ai_generated_scam_attempt"),
                    "Logistic regression")

# Diagnostic only: the same model with the possible-leakage flag added back.
lr_leak <- fit_and_score(make_recipe(),
                         "Logistic regression + AI scam flag (diagnostic)")

# The "predict the overall fraud rate for everyone" baseline gives every row
# the same score, so it cannot rank anything: ROC AUC is 0.5 by definition,
# and PR AUC equals the fraud rate in the validation set.
results <- bind_rows(
  tibble(model = "Constant fraud rate", roc_auc = 0.5,
         pr_auc = mean(val_set$fraud == "Fraud"),
         recall_fpr_1 = 0.01, recall_fpr_5 = 0.05, fit_seconds = 0),
  lr$metrics, lr_leak$metrics
) |>
  mutate(across(where(is.numeric), \(x) round(x, 3)))

results

# ---- Which predictors matter? ----

# Odds ratios: exp(coefficient). Above 1 raises the odds of fraud, below 1
# lowers them. Numeric variables are on different scales, so compare the 0/1
# columns with each other, not with the numeric ones.
odds <- lr$fitted |>
  extract_fit_parsnip() |>
  tidy() |>
  filter(term != "(Intercept)") |>
  mutate(odds_ratio = exp(estimate)) |>
  arrange(desc(odds_ratio)) |>
  select(term, odds_ratio, p.value)

odds

saveRDS(list(results = results, odds = odds,
             val_scores = lr$scored, val_scores_leak = lr_leak$scored),
        "results/logistic_results.rds")
