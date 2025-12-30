# Student Score Prediction using SVR

## Project Overview
This project uses Support Vector Regression (SVR) to predict a student's posttest score 
based on features like pretest score, school details, classroom, teaching method, and other demographics.

## Dataset
Columns:
- school, school_setting, school_type, classroom, teaching_method
- n_student, gender, lunch, pretest, posttest (target)

Target: `posttest` (continuous)

## Data Preparation
- Encode categorical variables using LabelEncoder
- Scale numerical features using StandardScaler
- Handle outliers in numerical features using IQR method

## Train-Test Split
Dataset split into training and testing sets (80-20 split)

## Algorithm
Support Vector Regression (SVR)
- Kernels used: RBF and Linear
- Hyperparameter tuning with RandomizedSearchCV
- Evaluated using **R2 score** for training and testing sets

## Model Saving and Inference
- Trained model saved using `joblib`
- Saved model can be loaded to predict posttest score for new student input

## Conclusion
This project demonstrates predicting student performance using SVR.  
Input features are used to predict posttest scores for inference on new data.
