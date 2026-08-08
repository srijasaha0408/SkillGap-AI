import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/student_data.csv")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)

print("\nFirst 5 Records")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nDataset Information")
df.info()

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Records")
print(df.duplicated().sum())

print("\nTarget Role Distribution")
print(df["Target_Role"].value_counts())

print("\nDegree Distribution")
print(df["Degree"].value_counts())

print("\nCollege Tier Distribution")
print(df["College_Tier"].value_counts())

print("\nEnglish Level Distribution")
print(df["English_Level"].value_counts())

print("\nCorrelation Matrix")
print(df.corr(numeric_only=True))

df.hist(figsize=(12, 10))
plt.tight_layout()
plt.show() 