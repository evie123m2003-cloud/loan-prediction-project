import pandas as pd
from pandas.io.xml import preprocess_data

df = pd.read_csv("data/train.csv")
print(df.head())
print(df.info())
print(df.isna().sum())
selected_features=[
    "Credit_History",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Education",
    "Loan_Amount_Term"
]
x = df[selected_features]
y = df["Loan_Status"]
print("x:", x.columns)
print(x.shape)
print(y.value_counts())
categorical_cols = x.select_dtypes(include="object").columns
numerical_cols =x.select_dtypes(include=["int64", "float64"]).columns
print("categorical_cols", categorical_cols)
print("numerical_cols",  numerical_cols)
from sklearn.model_selection import train_test_split
from sklearn.compose import  ColumnTransformer
from sklearn.pipeline import Pipeline
x_train, x_test, y_train, y_test =train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
print("x_train shape:", x_train.shape)
print("x_test shape:", x_test.shape)
print("y_train distribution:\n", y_train.value_counts())
print("y_test distribution:\n", y_test.value_counts())
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
categorical_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),
                                          ("onehot", OneHotEncoder(handle_unknown="ignore"))])
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
preprocessor = ColumnTransformer(transformers=[
    ("cat", categorical_transformer, categorical_cols),
    ("num", numerical_transformer, numerical_cols)
])
from sklearn.svm import SVC
model =Pipeline(steps=[("preprocessor", preprocessor),
                      ("clf", SVC())])
model.fit(x_train, y_train)
print("test accuracy:", model.score(x_test, y_test))
import joblib















