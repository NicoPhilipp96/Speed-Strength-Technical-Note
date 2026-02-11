#Round 1 Revisions
################################################################################
#R Code Demonstration Philipp et al. 2025
################################################################################

#Load Packages
library(tidyverse)
library(randomForest)
library(caret)
library(pdp)  
library(gridExtra)
library(segmented)
library(strucchange)
library(readxl)

################################################################################
#Original Study Data Not Provided
#Use Own Data if Applicable
################################################################################
df <- df_light_combined
################################################################################

df1 <- df %>%
  dplyr::select(`40YD`, `Relative Squat`, RelativeHangClean, `Broad Jump (m)`, `Vert Jump (m)`) %>%
  na.omit() %>%
  rename(
    yd40 = `40YD`,
    rel_squat = `Relative Squat`,
    rel_hang_clean = RelativeHangClean,
    broad_jump_m = `Broad Jump (m)`,
    vert_jump_m  = `Vert Jump (m)`
  )

set.seed(123)
folds <- createFolds(df1$yd40, k = 5, returnTrain = TRUE)

ctrl <- trainControl(
  method = "cv", number = 5,
  index = folds,
  savePredictions = "final"
)

#Linear Model
lm_model <- train(yd40 ~ ., data = df1, method = "lm", trControl = ctrl)

# Polynomial Model (2nd Degree)
# Check for curved relationships
poly_model <- train(
  yd40 ~ poly(rel_squat, 2) + poly(vert_jump_m, 2) + poly(broad_jump_m, 2) + poly(rel_hang_clean, 2), 
  data = df1, 
  method = "lm", 
  trControl = ctrl
)

#Compare Models
results <- resamples(list(Linear = lm_model, Polynomial = poly_model))
bwplot(results, metric = "RMSE") # Lower is better

# Fit simple versions for the test
fit_lin <- lm(yd40 ~ rel_squat + vert_jump_m + broad_jump_m, data = df1)
fit_poly <- lm(yd40 ~ poly(rel_squat, 2) + poly(vert_jump_m, 2) + poly(broad_jump_m, 2) + poly(rel_hang_clean, 2), data = df1)

anova(fit_lin, fit_poly)
AIC(fit_lin, fit_poly)

#Plot 


# Shared styling function to keep code clean
plot_style <- function(p, title) {
  p + geom_point(alpha = 0.3, size = 1) +
    geom_smooth(method = "lm", color = "blue", se = FALSE, linetype = "dashed", linewidth = 0.8) +
    geom_smooth(method = "lm", formula = y ~ poly(x, 2), color = "red", se = TRUE, fill = "red", alpha = 0.1) +
    theme_minimal(base_size = 10) +
    labs(title = title, x = NULL, y = "40yd Dash (s)")
}

# Squat
p1 <- plot_style(ggplot(df1, aes(x = rel_squat, y = yd40)), "Relative Squat (xkg)") + theme_classic()

# Vertical Jump
p2 <- plot_style(ggplot(df1, aes(x = vert_jump_m, y = yd40)), "Vertical Jump (m)") + theme_classic()

# Broad Jump
p3 <- plot_style(ggplot(df1, aes(x = broad_jump_m, y = yd40)), "Broad Jump (m)") + theme_classic()

#P Hang Clean
p4 <- plot_style(ggplot(df1, aes(x = rel_hang_clean, y = yd40)), "Relative Hang Clean (xkg)") + theme_classic()


# Combine plots
final_dashboard <- (p1 + p2) / (p3 + p4) + 
  plot_annotation(
    title = "40-Yard Dash Predictor: Linear vs. Polynomial - Light Group",
    subtitle = "Blue (Dashed) = Linear | Red (Solid) = 2nd Degree Polynomial" ) 

final_dashboard

#polynomial model fits the data better (lower AIC and RMSE values)
################################################################################
#Random Forest 
################################################################################
set.seed(123)

# 5-fold CV indices (same folds across all models)
folds <- createFolds(df1$yd40, k = 5, returnTrain = TRUE)

# Tune grid 
mtry_grid <- expand.grid(mtry = 1:(ncol(df1) - 1))

# RF hyperparameters 
ntree_val <- 2000        
nodesize_val <- 5        

# Create deterministic seeds:
# length = (#resamples * #tune combos) + 1
n_resamp <- 5
n_tune <- nrow(mtry_grid)

set.seed(123)
seeds <- vector(mode = "list", length = n_resamp + 1)
for (i in 1:n_resamp) seeds[[i]] <- sample.int(1e6, n_tune)
seeds[[n_resamp + 1]] <- sample.int(1e6, 1)

ctrl <- trainControl(
  method = "cv",
  number = 5,
  index = folds,
  savePredictions = "final",
  seeds = seeds,
  summaryFunction = defaultSummary  # returns RMSE, Rsquared, MAE
)

set.seed(123)

rf_model <- train(
  yd40 ~ .,
  data = df1,
  method = "rf",
  trControl = ctrl,
  tuneGrid = mtry_grid,
  ntree = ntree_val,
  nodesize = nodesize_val,
  importance = TRUE,
  metric = "RMSE"   # consistent target metric
)

rf_model$results
best_mtry <- rf_model$bestTune$mtry
best_mtry


###############################################################################
#RF-based Variable Importance
###############################################################################

varImp(rf_model, scale = FALSE)

raw_importance_data <- rf_model$finalModel$importance

print(raw_importance_data)

#permutation-based importance

imp_results <- importance(rf_model$finalModel, type = 1)
imp_results

# Convert to data frame
imp_df <- as.data.frame(imp_results) %>%
  rename(Importance = `%IncMSE`) %>%
  mutate(Variable = rownames(.)) %>%
  arrange(desc(Importance))

####################################
#Plot
vi_light <- ggplot(imp_df, aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "black") +
    geom_text(aes(label = sprintf("%.2f", Importance)), 
            color = "white", 
            hjust = 1.2,      
            size = 5,        
            fontface = "bold") + 
  
  coord_flip() +
  scale_x_discrete(labels = c(
    "rel_squat" = "Relative Squat Strength",
    "vert_jump_m"      = "Vertical Jump",
    "broad_jump_m"     = "Broad Jump",
    "rel_hang_clean"     = "Relative Hang Clean Strength"
  )) +
  theme_classic(base_size = 14) +
  labs(
    title = "Permutation-Based Variable Importance - Light Group",
    subtitle = "Predictor: % Increase in MSE",
    x = "Predictor",
    y = "% Increase in Model Error"
  )

vi_light

#heavy
vi_heavy <- ggplot(imp_df, aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "black") +
  geom_text(aes(label = sprintf("%.2f", Importance)), 
            color = "white", 
            hjust = 1.2,      
            size = 5,        
            fontface = "bold") + 
  
  coord_flip() +
  scale_x_discrete(labels = c(
    "rel_squat" = "Relative Squat Strength",
    "vert_jump_m"      = "Vertical Jump",
    "broad_jump_m"     = "Broad Jump",
    "rel_hang_clean"     = "Relative Hang Clean Strength"
  )) +
  theme_classic(base_size = 14) +
  labs(
    title = "Permutation-Based Variable Importance - Heavy Group",
    subtitle = "Predictor: % Increase in MSE",
    x = "Predictor",
    y = "% Increase in Model Error"
  )

vi_heavy

library(patchwork)
combined_vi <- (vi_light / vi_heavy) +
  plot_annotation(
    tag_levels = "A",  # labels panels A, B, ...
    theme = theme(
      plot.tag = element_text(size = 14, face = "bold"),
      plot.tag.position = c(0.01, 0.99)  # top-left inside each panel
    )
  )
combined_vi
################################################################################
################################################################################

df <- df %>%
  rename_with(make.names)
names(df)

################################################################################
#RF-derived ALE Plots
################################################################################

library(iml)

X <- df1 %>% dplyr::select(-yd40)
y <- df1$yd40

pred_fun <- function(model, newdata) {
  predict(model, newdata = newdata)
}

# Wrap the caret model (rf_model) for iml
predictor <- Predictor$new(
  model = rf_model,
  data  = X,
  y     = y,
  predict.function = pred_fun
)

# ALE for each predictor
ale_rel_squat <- FeatureEffect$new(predictor, feature = "rel_squat", method = "ale")
ale_broad     <- FeatureEffect$new(predictor, feature = "broad_jump_m", method = "ale")
ale_vert      <- FeatureEffect$new(predictor, feature = "vert_jump_m", method = "ale")
ale_hang      <- FeatureEffect$new(predictor, feature = "rel_hang_clean", method = "ale")

plot1 <- plot(ale_rel_squat) + labs(title = "ALE: Relative Squat") + theme_classic()
plot2 <- plot(ale_broad)     + labs(title = "ALE: Broad Jump (m)") + theme_classic()
plot3 <- plot(ale_vert)      + labs(title = "ALE: Vert Jump (m)") + theme_classic()
plot4 <- plot(ale_hang)      + labs(title = "ALE: Relative Hang Clean") + theme_classic()

#combine into one figure
gridExtra::grid.arrange(plot1, plot2, plot3, plot4, ncol = 2)

#prettier plots

X <- df1 %>% dplyr::select(-yd40)
y <- df1$yd40

pred_fun <- function(model, newdata) predict(model, newdata = newdata)

predictor <- Predictor$new(
  model = rf_model,
  data = X,
  y = y,
  predict.function = pred_fun
)

# choose features
feats <- c("rel_squat", "rel_hang_clean", "broad_jump_m", "vert_jump_m")

# compute 1D ALE for each feature
ale_1d <- purrr::map_dfr(feats, \(f) {
  eff <- FeatureEffect$new(predictor, feature = f, method = "ale", grid.size = 20)
  eff$results %>%
    rename(x = !!f, ale = .value) %>%
    mutate(feature = f) %>%
    arrange(x)
})

# nice labels
lab_map <- c(
  rel_squat = "Relative Squat (xBW)",
  rel_hang_clean = "Relative Hang Clean (xBW)",
  broad_jump_m = "Broad Jump (m)",
  vert_jump_m = "Vert Jump (m)"
)

p_ale_1d <- ggplot(ale_1d, aes(x = x, y = ale)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.4) +
  geom_line(linewidth = 1.1) +
  geom_rug(
    data = df1 %>% pivot_longer(all_of(feats), names_to = "feature", values_to = "x"),
    aes(x = x),
    inherit.aes = FALSE,
    sides = "b",
    alpha = 0.25
  ) +
  facet_wrap(~ feature, scales = "free_x", labeller = as_labeller(lab_map)) +
  theme_classic(base_size = 14) +
  labs(
    x = NULL,
    y = "ALE effect (centered)",
    title = "1D ALE curves (RF Model) - Light Group"
  )

p_ale_1d

################################################################################
#Start change point detection
################################################################################
#use example from broad jump data 

################################################################################
#ALE-based Change Point Detection
################################################################################

library(iml)
library(segmented)

X <- df1 %>% dplyr::select(-yd40)
y <- df1$yd40

pred_fun <- function(model, newdata) predict(model, newdata = newdata)

predictor <- Predictor$new(
  model = rf_model,
  data = X,
  y = y,
  predict.function = pred_fun
)

ale_vert <- FeatureEffect$new(
  predictor,
  feature = "rel_squat",
  method = "ale"
)

ale_df <- ale_vert$results %>%
  # iml typically stores x in a column named exactly as the feature
  rename(x = rel_squat, ale = .value) %>%
  arrange(x)

head(ale_df)

#Plot ale curve
ggplot(ale_df, aes(x = x, y = ale)) +
  geom_line(linewidth = 1.2) +
  theme_classic(base_size = 14) +
  labs(
    title = "ALE: effect of Relative Squat on predicted 40YD",
    x = "Relative Squat",
    y = "Accumulated Local Effect (centered)"
  )

#############################
#Segmented Regression on ALE
#############################
lm_ale <- lm(ale ~ x, data = ale_df)

# give segmented a starting guess near mid-range (helps convergence)
x0 <- median(ale_df$x)

seg_ale <- segmented(lm_ale, seg.Z = ~ x, psi = x0)
summary(seg_ale)

ale_df$seg_pred <- predict(seg_ale)

bp <- summary(seg_ale)$psi[, "Est."]


ggplot(ale_df, aes(x = x)) +
  geom_line(aes(y = ale), linewidth = 1.2) +
  geom_line(aes(y = seg_pred), linewidth = 1.2, color = "red") +
  #geom_vline(xintercept = bp, linetype = "dashed") +
  geom_vline(xintercept = 2.19, linetype = "dashed") +
  theme_classic(base_size = 14) +
  labs(
    title = "ALE with segmented breakpoint",
    x = "Vertical Jump (m)",
    y = "ALE (centered)"
  )

cat("Segmented breakpoint (x):", round(bp, 3), "\n")

# Davies test for existence of a breakpoint
davies_res <- davies.test(lm_ale, seg.Z = ~x)
print(davies_res)

################################################################################
#Bootstrap Breakpoint Estimates
################################################################################

X <- df1 %>% dplyr::select(-yd40)
y <- df1$yd40

pred_fun <- function(model, newdata) predict(model, newdata = newdata)

predictor <- Predictor$new(
  model = rf_model,
  data = X,
  y = y,
  predict.function = pred_fun
)

ale_obj <- FeatureEffect$new(
  predictor,
  feature = "rel_squat",
  method = "ale",
  grid.size = 20
)

ale_raw <- ale_obj$results
names(ale_raw)   


effect_col <- setdiff(names(ale_raw), "rel_squat")[1]
effect_col


ale_df <- ale_raw %>%
  transmute(
    x   = rel_squat,
    ale = .value
  ) %>%
  mutate(
    x   = as.numeric(x),
    ale = as.numeric(ale)
  ) %>%
  filter(is.finite(x), is.finite(ale)) %>%
  arrange(x)

str(ale_df)
summary(ale_df)

lm_ale <- lm(ale ~ x, data = ale_df)
summary(lm_ale)

lm_ale <- lm(ale ~ x, data = ale_df)

seg_ale <- segmented(lm_ale, seg.Z = ~ x, psi = median(ale_df$x))
bp <- as.numeric(summary(seg_ale)$psi[, "Est."])
bp

davies_res <- davies.test(lm_ale, seg.Z = ~ x)
davies_res

################################################
#Bootstrap CI for Metric of Interest 
#################################################

# --- settings ---
feature <- "rel_squat"
B <- 500
grid_size <- 20

pred_fun <- function(model, newdata) predict(model, newdata = newdata)

# Function: given a bootstrap sample of df1, compute ALE + segmented breakpoint
get_bp_boot <- function(df_boot, rf_model, feature, grid_size = 20) {
  Xb <- df_boot %>% dplyr::select(-yd40)
  yb <- df_boot$yd40
  
  predictor_b <- iml::Predictor$new(
    model = rf_model,
    data = Xb,
    y = yb,
    predict.function = pred_fun
  )
  
  ale_obj_b <- iml::FeatureEffect$new(
    predictor_b,
    feature = feature,
    method = "ale",
    grid.size = grid_size
  )
  
  ale_raw_b <- ale_obj_b$results
  
  # In your case, effect is .value and x is the feature name
  ale_df_b <- ale_raw_b %>%
    transmute(
      x   = .data[[feature]],
      ale = .value
    ) %>%
    mutate(
      x = as.numeric(x),
      ale = as.numeric(ale)
    ) %>%
    filter(is.finite(x), is.finite(ale)) %>%
    arrange(x)
  
  # segmented breakpoint
  lm_b <- lm(ale ~ x, data = ale_df_b)
  seg_b <- segmented::segmented(lm_b, seg.Z = ~ x, psi = median(ale_df_b$x))
  
  as.numeric(summary(seg_b)$psi[, "Est."])
}

# --- run bootstrap ---
set.seed(123)

bp_boot <- replicate(B, {
  idx <- sample.int(nrow(df1), replace = TRUE)
  df_boot <- df1[idx, , drop = FALSE]
  
  tryCatch(
    get_bp_boot(df_boot, rf_model = rf_model, feature = feature, grid_size = grid_size),
    error = function(e) NA_real_
  )
})

bp_boot <- bp_boot[is.finite(bp_boot)]

# --- CI ---
ci <- quantile(bp_boot, probs = c(0.025, 0.5, 0.975), na.rm = TRUE)
ci


hist(bp_boot, breaks = 30,
     main = paste0("Bootstrap breakpoint distribution (", feature, ")"),
     xlab = "Breakpoint")

abline(v = ci[c(1,2,3)], lty = c(2,1,2))

p1 <- ggplot(ale_df, aes(x = x, y = ale)) +
  annotate(
    "rect",
    xmin = ci[1], xmax = ci[3],
    ymin = -Inf, ymax = Inf,
    fill = "grey80", alpha = 0.4
  ) +
  geom_line(linewidth = 1.2) +
  geom_vline(xintercept = ci[2], linewidth = 1, linetype="dashed") +
  geom_line(aes(y = seg_pred), linewidth = 1.2, color = "red", alpha = 0.75) +
  theme_classic(base_size = 14) +
  labs(
    title = "ALE of Vertical Jump on 40-yard Dash - Light Group",
    subtitle = "Gray Area = Bootstrap CI for Breakpoint",
    x = "Vertical Jump (m)",
    y = "ALE (centered)"
  ) +
  annotate(
    "text",
    x = ci[3],
    y = max(ale_df$ale, na.rm = TRUE),
    label = paste0(
      "BP=", round(ci[2], 2),
      " (95% CI: ", round(ci[1], 2), ", ", round(ci[3], 2), ")"
    ),
    hjust = -0.05, vjust = 1
  )

#shaded grey area highlights 95% CI



p2 <- ggplot(ale_df, aes(x = x, y = ale)) +
  annotate(
    "rect",
    xmin = ci[1], xmax = ci[3],
    ymin = -Inf, ymax = Inf,
    fill = "grey80", alpha = 0.4
  ) +
  geom_line(linewidth = 1.2) +
  geom_vline(xintercept = ci[2], linewidth = 1, linetype="dashed") +
  geom_line(aes(y = seg_pred), linewidth = 1.2, color = "red", alpha = 0.75) +
  theme_classic(base_size = 14) +
  labs(
    title = "ALE of Relative Squat Strength on 40-yard Dash - Light Group",
    subtitle = "Gray Area = Bootstrap CI for Breakpoint",
    x = "Relative Squat (xkg)",
    y = "ALE (centered)"
  ) +
  annotate(
    "text",
    x = ci[3],
    y = max(ale_df$ale, na.rm = TRUE),
    label = paste0(
      "BP=", round(ci[2], 2),
      " (95% CI: ", round(ci[1], 2), ", ", round(ci[3], 2), ")"
    ),
    hjust = -0.05, vjust = 1
  )

combined_ci <- (p1 / p2) +
  plot_annotation(
    tag_levels = "A")
combined_ci
