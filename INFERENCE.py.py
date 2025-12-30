import numpy as np
import joblib
import pandas as pd

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\SVM\SVR\SVR_SAVED_MODEL(STUDENT_SCORE_PRED).pkl"

model = joblib.load(save_path)

user_input = input("ENTER =>school,school_setting,school_type,classroom,teaching_method,n_student,gender,lunch,pretest\n")

# CONVERT_STRING_TO_ARRAY:
# ============================================================
user =np.array(list(map(float,user_input.split(","))))

# 1_DIA_TO_2_DIA:
# =============================================================
user_input = user.reshape(1,-1)

# PREDICTION:
# ==================================================================
output = model.predict(user_input)
print(f"STUDENT_CAN_SCORE_===> {output[0]}")
