# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from xgboost import XGBRegressor
# import pickle

# # Load dataset
# df = pd.read_csv("Placement_Data_Full_Class_1.csv")

# # Drop serial number
# df = df.drop('sl_no', axis=1)

# # Fill missing salary with 0
# df['salary'] = df['salary'].fillna(0)

# # Encode categorical columns
# cols = ['gender', 'ssc_b', 'hsc_b','hsc_s', 'degree_t','workex','specialisation', 'status']
# le = LabelEncoder()
# df[cols] = df[cols].apply(le.fit_transform)

# # Features & target
# X = df.iloc[:, :-1].values
# Y = df.iloc[:, -1].values

# # Train-test split
# X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=100)

# # Train XGBoost Regressor
# model = XGBRegressor()
# model.fit(X_train, Y_train)

# # Save model
# with open("placement_model.pkl", "wb") as f:
#     pickle.dump(model, f)

# print("✅ Model trained and saved as placement_model.pkl")

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import pickle

# Load dataset
df = pd.read_csv("Placement_Data_Full_Class_1.csv")

df = df.drop("sl_no", axis=1)
df["salary"] = df["salary"].fillna(0)

cols = ['gender', 'ssc_b', 'hsc_b','hsc_s', 'degree_t','workex','specialisation', 'status']
le = LabelEncoder()
df[cols] = df[cols].apply(le.fit_transform)

X = df.iloc[:, :-1].values
Y = df.iloc[:, -1].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=100)

model = XGBRegressor()
model.fit(X_train, Y_train)

with open("placement_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as placement_model.pkl")
