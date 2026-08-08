import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("=" * 50)
print("DATA PREPROCESSING")
print("=" * 50)

df = pd.read_csv("data/student_data.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

df["Technical_Score"] = (
    df["Python"] +
    df["SQL"] +
    df["Git"] +
    df["DSA"] / 10
) 

df["Experience_Score"] = (
    df["Projects"] + df["Internships"]
) 

df["Academic_Score"] = df["CGPA"] * 10

numeric_cols = [
    "CGPA",
    "Projects",
    "Internships",
    "DSA",
    "Communication",
    "Certifications",
    "Readiness_Score" 
] 

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[
        (df[col] >= lower) &
        (df[col] <= upper)
    ]

encoders = {}

categorical_cols = [
    "Target_Role",
    "Degree",
    "College_Tier",
    "English_Level"
]

for col in categorical_cols:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

    encoders[col] = encoder

scaler = StandardScaler()

scale_cols = [
    "CGPA",
    "Projects",
    "Internships",
    "DSA",
    "Communication",
    "Certifications",
    "Technical_Score",
    "Experience_Score",
    "Academic_Score"

] 

df[scale_cols] = scaler.fit_transform(df[scale_cols])

print("\nProcessed Dataset:")
print(df.head())

print("\nFinal Dataset Shape:")
print(df.shape)

df.to_csv(
    "data/student_data_clean.csv",
    index=False
)

models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

joblib.dump(
    scaler,
    models_dir / "scaler.pkl"
)

joblib.dump(
    encoders,
    models_dir / "encoders.pkl"
)

print("\nClean Dataset Saved Successfully!")
print("Location : data/student_data_clean.csv")

print("\nScaler Saved Successfully!")
print("Location : models/scaler.pkl")

print("\nEncoders Saved Successfully!")
print("Location : models/encoders.pkl") 