import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVR
from sklearn.metrics import r2_score

# DATA:
# ======================================================
data=pd.read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\SVM\SVR\STUDENT_SCORE.csv",encoding="latin1",on_bad_lines='skip')
print(data.head(5))
# print(data.describe())
# print(data.shape)
# print(data.isnull().sum())
# print(data.info)
# print(data.columns)

x=data.drop(columns=["posttest","student_id"])
y=data["posttest"]
# print(x.columns)
# OUTLIERS_CHECKING:
# ==========================================================
numerical_data=x.select_dtypes(include=[np.number])
print(numerical_data.head(5))

q1= numerical_data.quantile(0.25)
q3 = numerical_data.quantile(0.75)
IQR = q3 - q1

lower_bound = q1 - 1.5 * IQR
upper_boumd = q3 + 1.5 * IQR
#
# print(lower_bound)
# print(upper_boumd)

numerical_data = numerical_data[(numerical_data >= lower_bound) & (numerical_data <= upper_boumd)]

categorical_dataset=x.select_dtypes(exclude=[np.number])

cleaned_x=pd.concat([numerical_data,categorical_dataset],axis=1)
# print(cleaned_x.head())
# print(cleaned_x.columns)

columns=['n_student','pretest', 'school', 'school_setting', 'school_type','classroom', 'teaching_method','gender', 'lunch']

for i in columns:
    if cleaned_x[i].dtype== "object":
        le=LabelEncoder()
        cleaned_x[i] = le.fit_transform(cleaned_x[i])
# print(cleaned_x.dtypes)

# TRAIN_TEST_SPLIT:
# =========================================
x_train,x_test,y_train,y_test=train_test_split(cleaned_x,y,test_size=0.2,random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# MODEL BUILDING:
# =======================================
sv = SVR()
# print(sv.get_params())
param={"kernel":["rbf","linear"],
       "C": [0.1, 1, 10, 100]}

rs=RandomizedSearchCV(estimator=sv,param_distributions=param,n_iter=10,scoring="r2")
rs.fit(x_train,y_train)
best_model=rs.best_estimator_

# MODEL_POREDICATION:
# =========================================
y_pre= best_model.predict(x_test)

# UNDERFITTING_OVERFITTING_CHECKING:
# ===========================================
training_accuracy = r2_score(y_train,best_model.predict(x_train))
print("training_accuracy",training_accuracy)
test_accuracy = r2_score(y_test,y_pre)
print("test_accuracy",test_accuracy)

# SAVED_MODEL:
import joblib
import numpy as np

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\SVM\SVR\SVR_SAVED_MODEL(STUDENT_SCORE_PRED).pkl"

joblib.dump(best_model,save_path)

print("MODEL_HAS_SAVED")