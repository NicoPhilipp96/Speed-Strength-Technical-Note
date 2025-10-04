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

################################################################################
#Original Study Data Not Provided
#Use Own Data if Applicable
################################################################################

################################################################################
#Random Forest Regression
################################################################################

set.seed(123)  # Set seed for reproducibility

df <- df %>%
  dplyr::select(`40YD`, `Relative Squat`, RelativeHangClean, `Broad Jump (m)`, `Vert Jump (m)`) %>%
  na.omit()

#Caret's trainControl with 5-fold CV
ctrl <- trainControl(method = "cv", number = 5)

rf_model <- train(
  `40YD` ~ .,
  data = df,
  method = "rf",
  trControl = ctrl,
  importance = TRUE
)

rf_model

#Variable Importance

varImp(rf_model)

df <- df %>%
  rename_with(make.names)
names(df)

rf <- randomForest(`X40YD` ~ ., data = df, importance = TRUE)
importance(rf)

################################################################################
#Plot var importance
################################################################################
# extract & convert to tibble

vi <- varImp(rf_model)$importance %>%
  rownames_to_column("Variable") %>%
  as_tibble()

ggplot(vi, aes(x = reorder(Variable, Overall), y = Overall)) +
  geom_col(fill = "black") +
  coord_flip() +
  scale_x_discrete(labels = c(
    "`Relative Squat`" = "Relative Squat Strength",
    "`Vert Jump`"      = "Vertical Jump",
    "`Broad Jump`"     = "Broad Jump",
    "RelativeHangClean"     = "Relative Hang Clean Strength"
  )) +
  labs(
    title = "Variable Importance (scaled to 100) - Heavy Group",
    x = "Predictor",
    y = "Importance (Relative to Max)"
  ) +
  theme_classic(base_size = 14)

################################################################################
#Plot Partial Dependence Plots
################################################################################
p1_light <- pdp::partial(rf, pred.var = "Relative.Squat", plot = TRUE)
p2_light <- pdp::partial(rf, pred.var = "Broad.Jump..m.", plot = TRUE)
p3_light <- pdp::partial(rf, pred.var = "Vert.Jump..m.", plot = TRUE)
p4_light <- pdp::partial(rf, pred.var = "RelativeHangClean", plot = TRUE)

#Combine into one figure
gridExtra::grid.arrange(p1_light, p2_light, p3_light, p4_light, ncol = 2)

################################################################################
#Start change point detection
################################################################################
#Example for vertical jump - may use other variables as well

p1 <- partial(rf, pred.var = "Vert.Jump..m.", plot = TRUE)

pdp_df <- partial(rf, pred.var = "Vert.Jump..m.", plot = FALSE)
head(pdp_df)

#Plot pdp
ggplot(pdp_df, aes(x = Vert.Jump..m., y = yhat)) +
  geom_line() +
  theme_minimal()

################################################################################
#Segmented Regression Model Approach
################################################################################
library(segmented)

# Fit a linear model first
lm_fit <- lm(yhat ~ Vert.Jump..m., data = pdp_df)

# Estimate breakpoint
seg_fit <- segmented(lm_fit, seg.Z = ~Vert.Jump..m.)

summary(seg_fit)

#plot the segmented fit 

plot(pdp_df$Vert.Jump..m., pdp_df$yhat, pch = 16,
     xlab = "Vertical Jump", ylab = "Predicted Outcome")
plot(seg_fit, add = TRUE, col = "red")

#better plot

pdp_df$seg_pred <- predict(seg_fit)

ggplot(pdp_df, aes(x = Vert.Jump..m.)) +
  geom_line(aes(y = yhat), size=1.5) +
  geom_line(aes(y = seg_pred), color = "red", size=1.5) +
  theme_classic() +
  geom_vline(xintercept = 0.8, linetype="dashed", size=1) +
  annotate("text",
           x = 0.8 + 0.02,  # slightly to the right of the line
           y = max(pdp_df$yhat),  # top of the plot
           label = "*Breakpoint: 0.8 m",
           hjust = 0,
           vjust = -0.5,
           size = 5) +
  labs(
    title = paste("Partial Dependence of 40YD on Vertical Jump - Light Group"),
    x = "Vertical Jump (m)",
    y = "Predicted 40YD Time (s)"
  ) +
  theme_classic(base_size = 14)

#extract break or saturation point
breakpoint <- summary(seg_fit)$psi[, "Est."]

cat("Breakpoint:", round(breakpoint, 2), "\n")

# Davies test for existence of a breakpoint
davies_res <- davies.test(lm_fit, seg.Z = ~Vert.Jump..m.)
print(davies_res)


################################################################################
#Frequentist Appraoch with strucchange::breakpoints()
################################################################################

library(strucchange)

# Fit a simple linear model to your PDP data
lm_fit <- lm(yhat ~ Vert.Jump..m., data = pdp_df)

# Find breakpoints
# directly pass formula & data to breakpoints()
bp_fit <- breakpoints(yhat ~ Vert.Jump..m., data = pdp_df)
summary(bp_fit)

#Plot BIC and Residual Sum of Squares to Determine Number of Breakpoints
plot(bp_fit)
title(sub = "Relative Squat Strength - 40-yard Dash (Light Group)")

# extract the estimated breakpoint(s)
breaks <- bp_fit$breakpoints
break_x <- pdp_df$Vert.Jump..m.[breaks]

# Get fitted values from the model with chosen breakpoints (e.g., 1)
fitted_values <- fitted(bp_fit, breaks = 4)

pdp_df$fitted_break <- fitted_values

ggplot(pdp_df, aes(x = Vert.Jump..m.)) +
  geom_line(aes(y = yhat), color = "black", alpha = 1, size = 1.5) +
  geom_line(aes(y = fitted_break), color = "red", size = 1) +
  geom_vline(xintercept = break_x, linetype = "dashed", color = "black") +
  labs(title = "PDP with Estimated Breakpoint - Heavy Group",
       y = "Predicted Outcome",
       x = "Vertical Jump (m)") +
  theme_classic() +
  annotate("text", x = break_x, y = max(pdp_df$yhat), label = paste0("Breakpoint: ", round(break_x, 2)), hjust = -0.1)


#breakpoints significant?
lm_fit <- lm(yhat ~ Vert.Jump..m., data = pdp_df)
sctest(yhat ~ Vert.Jump..m., type = "supF", data = pdp_df)
# or
sctest(lm_fit, type = "supF")
