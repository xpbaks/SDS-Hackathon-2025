# Preliminary step
# Remove all objects from memory
rm(list = ls())
set.seed(448)  # For reproducibility

library(ggplot2)
library(leaps)
library(ROCR) #ROC Curve
library(kknn) 
library(rpart)
library(gbm)

Insurance <- read.csv("Insurance.csv") 

summary(Insurance)

# Checking if there are any missing variables
anyNA(Insurance)
colSums(is.na(Insurance))

# Change some variables to factors as they were character
Insurance$sex <- as.factor(Insurance$sex)
Insurance$smoker <- as.factor(Insurance$smoker)
Insurance$region <- as.factor(Insurance$region)
summary(Insurance)

#Removing outliers (by Tukey's Rule)
boxplot(Insurance$charges)
title(main="Distribution of Insurance charges")
q1 = quantile(Insurance$charges, prob=0.25)
q3 = quantile(Insurance$charges, prob=0.75)
iqr = q3 - q1
upper_limit = q3 + 1.5 * iqr
lower_limit = q1 - 1.5 * iqr
Insurance_original = Insurance[Insurance$charges > lower_limit & Insurance$charges < upper_limit,]
# 1338 observations dropped to 1199, remove outliers which can be those having special health conditions

## we will use all variables except region as with domain knowledge, region would not affect insurance charges
variables = c('charges','age','sex','bmi','children','smoker')
insurance_test = Insurance_original[,variables]

ggplot(Insurance, aes(age)) + geom_histogram(binwidth = 5, fill = "skyblue", color = "black")
ggplot(Insurance, aes(bmi)) + geom_histogram(binwidth = 2, fill = "orange", color = "black")
ggplot(Insurance, aes(charges)) + geom_histogram(binwidth = 2000, fill = "green", color = "black")
ggplot(Insurance, aes(sex)) + geom_bar(fill = "lightblue")
ggplot(Insurance, aes(smoker)) + geom_bar(fill = "lightcoral")
ggplot(Insurance, aes(region)) + geom_bar(fill = "palegreen")
ggplot(Insurance, aes(age, charges)) + geom_point(alpha = 0.5)
ggplot(Insurance, aes(bmi, charges)) + geom_point(alpha = 0.5)
ggplot(Insurance, aes(sex, charges)) + geom_boxplot(fill = "lightblue")
ggplot(Insurance, aes(smoker, charges)) + geom_boxplot(fill = "lightcoral")

# During the EDA process, we noticed that being a smoker had a significant impact on the distribution of insurance charges. 
# To address this, we decided to build two separate models: one for smokers, one for non smokers

# For Smokers
smokers_index <- which(insurance_test$smoker == "yes") # Find smoker indices in original train data
smoker_data <- insurance_test[smokers_index, ]
n_smokers <- nrow(smoker_data)
ntrain_smokers <- round(0.6 * n_smokers)
smoker_train_idx <- sample(1:n_smokers, ntrain_smokers)
train_smoker <- smoker_data[smoker_train_idx, ]
test_smoker <- smoker_data[-smoker_train_idx, ]

# For Non-Smokers
nonsmokers_index <- which(insurance_test$smoker == "no")
nonsmoker_data <- insurance_test[nonsmokers_index, ]
n_nonsmokers <- nrow(nonsmoker_data)
ntrain_nonsmokers <- round(0.6 * n_nonsmokers)
nonsmoker_train_idx <- sample(1:n_nonsmokers, ntrain_nonsmokers)
train_nonsmoker <- nonsmoker_data[nonsmoker_train_idx, ]
test_nonsmoker <- nonsmoker_data[-nonsmoker_train_idx, ]

# We will start with the baseline multiple linear regression model
# linear model for Smokers
lm_fit_smoker = lm(charges ~ age + bmi + sex + children, data=train_smoker)
lm_pred_smoker = predict(lm_fit_smoker, newdata=test_smoker)
summary(lm_fit_smoker)$adj.r.squared # AdjR2 0.3669403
plot(test_smoker$charges, lm_pred_smoker, 
     main = "Actual vs Predicted insurance charges for smokers, Linear Regression", 
     xlab = "Actual insurance charges for smokers", 
     ylab = "Predicted insurance charges for smokers", pch=20, cex=0.5)
abline(a = 0, b = 1, col = "red")
sqrt(mean((test_smoker$charges - lm_pred_smoker) ** 2)) #RMSE = 3657.944

# linear model for Non-smokers
lm_fit_nonsmoker = lm(charges ~ age + bmi + sex + children, data=train_nonsmoker)
lm_pred_nonsmoker = predict(lm_fit_nonsmoker, newdata=test_nonsmoker)
summary(lm_fit_nonsmoker)$adj.r.squared # AdjR2 0.4282738
plot(test_nonsmoker$charges, lm_pred_nonsmoker, 
     main = "Actual vs Predicted insurance charges for Non-smokers, Linear Regression", 
     xlab = "Actual insurance charges for Non-smokers", 
     ylab = "Predicted insurance charges for Non-smokers", pch=20, cex=0.5)
abline(a = 0, b = 1, col = "red")
sqrt(mean((test_nonsmoker$charges - lm_pred_nonsmoker) ** 2)) #RMSE = 4640.393


# Then Random forest method
library(randomForest)
# for smoker
rf_fit_smoker <- randomForest(charges ~ age + sex + bmi  + children, data=train_smoker, ntree=500)
rf_pred_smoker <- predict(rf_fit_smoker, newdata=test_smoker)
rf_rmse_smoker <- sqrt(mean((test_smoker$charges - rf_pred_smoker)^2))
rf_rmse_smoker ## RMSE = 3166.141

# for non smoker
rf_fit_nonsmoker <- randomForest(charges ~ age + sex + bmi + children, data=train_nonsmoker, ntree=500)
rf_pred_nonsmoker <- predict(rf_fit_nonsmoker, newdata=test_nonsmoker)
rf_rmse_nonsmoker <- sqrt(mean((test_nonsmoker$charges - rf_pred_nonsmoker)^2))
rf_rmse_nonsmoker ## RMSE = 4893.3



# GBM
# for smoker
gbm_smoker <- gbm(
  charges ~ age + sex + bmi + children,
  data = train_smoker,
  distribution = "gaussian",
  n.trees = 1000,
  interaction.depth = 3,   # Try also 2 or 4 if overfitting/underfitting
  shrinkage = 0.01,        # Learning rate
  cv.folds = 5,
  verbose = FALSE
)

# Find optimal number of trees using cross-validation
best_iter_smoker <- gbm.perf(gbm_smoker, method = "cv")

# Prediction & RMSE calculation
gbm_pred_smoker <- predict(gbm_smoker, test_smoker, n.trees = best_iter_smoker)
rmse_smoker <- sqrt(mean((test_smoker$charges - gbm_pred_smoker)^2))
rmse_smoker



#for nonsmoker
gbm_nonsmoker <- gbm(
  charges ~ age + sex + bmi + children,
  data = train_nonsmoker,
  distribution = "gaussian",
  n.trees = 1000,
  interaction.depth = 3,
  shrinkage = 0.01,
  cv.folds = 5,
  verbose = FALSE
)

best_iter_nonsmoker <- gbm.perf(gbm_nonsmoker, method = "cv")

gbm_pred_nonsmoker <- predict(gbm_nonsmoker, test_nonsmoker, n.trees = best_iter_nonsmoker)
rmse_nonsmoker <- sqrt(mean((test_nonsmoker$charges - gbm_pred_nonsmoker)^2))
rmse_nonsmoker
