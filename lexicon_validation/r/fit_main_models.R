# Fit the main word-effect models on the per-query table.
#
# usage: Rscript fit_main_models.R QUERY_TABLE.csv OUTPUT.json
#
# Per outcome (gain, precision, precision_joint), on the rows where the
# outcome is known:
#   mixed: outcome ~ is_word + component + (1 | type) + (1 | speaker), lme4,
#          Wald 95% intervals
#   lm:    the same fixed effects with OLS, standard errors clustered on type
#          and speaker (two-way: type + speaker - type x speaker)
# Component dummies (reference a) are centred on their mean over the rows
# used, so the intercept is the cb mean at the pooled component mix.
# See docs/PLAN_word_effect_models.md.

suppressPackageStartupMessages({
  library(data.table)
  library(jsonlite)
  library(lme4)
})

args <- commandArgs(trailingOnly = TRUE)
queries <- fread(args[1], na.strings = "NA",
  colClasses = list(character = c("type", "speaker", "component")))
outcomes <- c("gain", "precision", "precision_joint")

component_columns <- function(component) {
  component <- relevel(factor(component), ref = "a")
  dummies <- model.matrix(~ component)[, -1, drop = FALSE]
  colnames(dummies) <- sub("^component", "component_", colnames(dummies))
  centres <- colMeans(dummies)
  dummies <- sweep(dummies, 2, centres)
  attr(dummies, "centres") <- centres
  dummies
}

intervals <- function(estimate, se) {
  lapply(setNames(seq_along(estimate), names(estimate)), function(i)
    list(estimate = unname(estimate[i]), se = unname(se[i]),
      ci_low = unname(estimate[i] - 1.96 * se[i]),
      ci_high = unname(estimate[i] + 1.96 * se[i])))
}

clustered_vcov <- function(X, residuals, clusters) {
  bread <- solve(crossprod(X))
  scores <- X * residuals
  meat <- function(g) crossprod(rowsum(scores, g))
  bread %*% Reduce(`+`, lapply(clusters$add, meat)) %*% bread -
    bread %*% meat(clusters$subtract) %*% bread
}

predicted_means <- function(fixed, dummies) {
  centres <- attr(dummies, "centres")
  levels <- c("a", sub("^component_", "", colnames(dummies)))
  result <- list()
  for (level in levels) {
    indicator <- as.numeric(paste0("component_", level) == colnames(dummies))
    shift <- sum(fixed[colnames(dummies)] * (indicator - centres))
    base <- fixed[["(Intercept)"]] + shift
    result[[level]] <- list(cross_boundary = base,
      word = base + fixed[["is_word"]])
  }
  result
}

fit_outcome <- function(outcome) {
  data <- queries[!is.na(queries[[outcome]])]
  dummies <- component_columns(data$component)
  design <- cbind(data[, .(y = get(outcome), is_word, type, speaker)],
    as.data.table(dummies))
  terms <- paste(c("is_word", colnames(dummies)), collapse = " + ")

  mixed <- lmer(as.formula(paste("y ~", terms,
    "+ (1 | type) + (1 | speaker)")), data = design, REML = TRUE)
  fixed <- fixef(mixed)
  variance <- as.data.frame(VarCorr(mixed))

  ols <- lm(as.formula(paste("y ~", terms)), data = design)
  X <- model.matrix(ols)
  clusters <- list(add = list(design$type, design$speaker),
    subtract = paste(design$type, design$speaker))
  vcov_lm <- clustered_vcov(X, residuals(ols), clusters)

  list(
    n = nrow(data),
    n_types = uniqueN(data$type),
    n_speakers = uniqueN(data$speaker),
    raw_mean = as.list(data[, .(m = mean(get(outcome))),
      by = dataset][, setNames(m, dataset)]),
    component_share = as.list(data[, .N, by = .(dataset, component)][
      , share := N / sum(N), by = dataset][
      , setNames(share, paste(dataset, component, sep = ":"))]),
    mixed = list(
      fixed = intervals(fixed, sqrt(diag(as.matrix(vcov(mixed))))),
      variance = setNames(as.list(variance$vcov), variance$grp),
      predicted = predicted_means(fixed, dummies),
      converged = is.null(mixed@optinfo$conv$lme4$messages)),
    lm = list(fixed = intervals(coef(ols), sqrt(diag(vcov_lm))))
  )
}

summary <- setNames(lapply(outcomes, fit_outcome), outcomes)
write_json(summary, args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)
