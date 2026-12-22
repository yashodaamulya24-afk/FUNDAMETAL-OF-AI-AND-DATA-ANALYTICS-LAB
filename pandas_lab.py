import pandas as pd
import numpy as np
import time

print("="*50)
print("1. LOAD DATASET")
print("="*50)
# Real-world Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print(f"Dataset Loaded Successfully! Shape: {df.shape}")

print("\n" + "="*50)
print("2. INSPECT STRUCTURE")
print("="*50)
print(df.head())
print("\n--- Info ---")
print(df.info())
print("\n--- Describe ---")
print(df.describe())
print("\n--- Missing Values BEFORE Cleaning ---")
print(df.isnull().sum())
print(f"\nDuplicates BEFORE: {df.duplicated().sum()}")

print("\n" + "="*50)
print("3. DATA CLEANING")
print("="*50)
# 1. Handle Missing Values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Cabin'] = df['Cabin'].fillna('Unknown')

# 2. Handle Duplicates
df = df.drop_duplicates()

# 3. Fix Incorrect Data Types
df['Survived'] = df['Survived'].astype('int')
df['Pclass'] = df['Pclass'].astype('category')
df['Age'] = df['Age'].astype('int')
df['Fare'] = df['Fare'].astype('float')

print("Missing Values AFTER Cleaning:")
print(df.isnull().sum())
print(f"Duplicates AFTER: {df.duplicated().sum()}")
print(f"Cleaned Shape: {df.shape}")
print(df.dtypes)

print("\n" + "="*50)
print("4. FILTER, SORT, GROUP & AGGREGATE")
print("="*50)
# Filter: Survivors who paid Fare > 100
filtered = df[(df['Survived'] == 1) & (df['Fare'] > 100)]
print(f"Survivors with Fare > 100: {len(filtered)}")
print(filtered[['Name','Age','Fare','Pclass']].head())

# Sort: Top 5 Richest Passengers
print("\n--- Top 5 Highest Fare Passengers (Sorted) ---")
print(df.sort_values(by='Fare', ascending=False)[['Name','Age','Fare','Pclass']].head())

# Group & Aggregate: Survival rate by Pclass
print("\n--- Average Age & Fare by Pclass ---")
print(df.groupby('Pclass', observed=True).agg(
    Avg_Age=('Age','mean'),
    Avg_Fare=('Fare','mean'),
    Total_Passengers=('PassengerId','count'),
    Survival_Rate=('Survived','mean')
))

print("\n" + "="*50)
print("5. NUMPY VECTORISED vs PYTHON LOOP")
print("="*50)
# Task: Calculate Fare with 10% Tax

# Method 1: NumPy Vectorised
start = time.time()
df['Fare_Tax_Vectorised'] = df['Fare'].values * 1.10
vector_time = time.time() - start
print(f"NumPy Vectorised Time: {vector_time:.6f} seconds")

# Method 2: Python Loop
start = time.time()
fare_tax_loop = []
for fare in df['Fare']:
    fare_tax_loop.append(fare * 1.10)
df['Fare_Tax_Loop'] = fare_tax_loop
loop_time = time.time() - start
print(f"Python Loop Time: {loop_time:.6f} seconds")

print(f"\nConclusion: NumPy is {loop_time/vector_time:.2f}x FASTER than Python Loop!")
print(df[['Fare','Fare_Tax_Vectorised']].head())
print("\n--- LAB COMPLETED SUCCESSFULLY ---")