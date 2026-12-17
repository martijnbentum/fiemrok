# Fit the phone-distance control models on the per-query table.
#
# usage: Rscript fit_secondary_models.R QUERY_TABLE.csv OUTPUT.json
#
# Per (outcome, term) in FITS, on one shared row mask (rows where the
# outcome is known; the term must be finite on those rows):
#   main:     outcome ~ is_word + component + (1 | type) + (1 | speaker)
#   adjusted: outcome ~ is_word + component + term + (1 | type) + (1 | speaker)
# Both lme4 REML fits with Wald 95% intervals. Component dummies (reference
# a) and the term are centred on their mean over the rows used, as in
# fit_main_models.R. No OLS check or likelihood-ratio test.
# Also per fit: the mean of the uncentred term per dataset and its
# correlation with n_phones, both on the fit rows.
# See docs/PLAN_word_effect_secondary_phone_distance.md.

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
  library(lme4)
})

args <- commandArgs(trailingOnly = TRUE)
queries <- fread(args[1], na.strings = "NA",
  colClasses = list(character = c("type", "speaker", "component")))
fits <- list(c("precision", "competitor_phone"),
  c("precision", "competitor_feature"), c("gain", "baseline_phone"),
  c("gain", "baseline_feature"))

component_columns <- function(component) {
  component <- relevel(factor(component), ref = "a")
  dummies <- model.matrix(~ component)[, -1, drop = FALSE]
  colnames(dummies) <- sub("^component", "component_", colnames(dummies))
  sweep(dummies, 2, colMeans(dummies))
}

interval <- function(fixed, V, name) {
  estimate <- unname(fixed[name])
  se <- sqrt(V[name, name])
  list(estimate = estimate, se = se, ci_low = estimate - 1.96 * se,
    ci_high = estimate + 1.96 * se)
}

mixed_fit <- function(design, terms) {
  model <- lmer(as.formula(paste("y ~", paste(terms, collapse = " + "),
    "+ (1 | type) + (1 | speaker)")), data = design, REML = TRUE)
  fixed <- fixef(model)
  V <- as.matrix(vcov(model))
  result <- list(is_word = interval(fixed, V, "is_word"),
    converged = is.null(model@optinfo$conv$lme4$messages))
  if ("term" %in% terms) result$term <- interval(fixed, V, "term")
  result
}

fit_one <- function(outcome, term) {
  data <- queries[!is.na(queries[[outcome]])]
  if (!all(is.finite(data[[term]])))
    stop(paste(term, "is not finite on the", outcome, "rows"))
  dummies <- component_columns(data$component)
  design <- cbind(data[, .(y = get(outcome), is_word, type, speaker,
    term = get(term) - mean(get(term)))], as.data.table(dummies))
  base_terms <- c("is_word", colnames(dummies))
  main <- mixed_fit(design, base_terms)
  adjusted <- mixed_fit(design, c(base_terms, "term"))
  list(
    outcome = outcome, term = term,
    n = nrow(data),
    n_types = uniqueN(data$type),
    n_speakers = uniqueN(data$speaker),
    main = main,
    adjusted = adjusted,
    is_word_change = adjusted$is_word$estimate - main$is_word$estimate,
    term_mean = as.list(data[, .(m = mean(get(term))),
      by = dataset][, setNames(m, dataset)]),
    term_phone_count_correlation = cor(data[[term]], data$n_phones)
  )
}

summary <- setNames(lapply(fits, function(f) fit_one(f[1], f[2])),
  sapply(fits, paste, collapse = "~"))
write_json(summary, args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)
