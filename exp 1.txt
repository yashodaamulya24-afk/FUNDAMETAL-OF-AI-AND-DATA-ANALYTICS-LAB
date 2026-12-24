import time
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
LOCAL_FILE = "titanic.csv"


# Function to print headings
def line(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# 1. Load dataset
try:
    df = pd.read_csv(LOCAL_FILE)
    print("Loaded dataset from disk")

except FileNotFoundError:
    df = pd.read_csv(URL)
    df.to_csv(LOCAL_FILE, index=False)
    print("Downloaded dataset from URL")


# 2. Inspect dataset
line("2. INSPECTING THE DATA")

print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())


# 3. Clean the data
line("3. CLEANING THE DATA")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna("Unknown")

print("Missing values after filling:")
print(df.isnull().sum().sum())

# Remove duplicates
before = len(df)
df = df.drop_duplicates()

print("Duplicates removed:", before - len(df))

# Convert data types
df["Survived"] = df["Survived"].astype(bool)
df["Pclass"] = df["Pclass"].astype("category")
df["Sex"] = df["Sex"].astype("category")
df["Embarked"] = df["Embarked"].astype("category")
df["Age"] = df["Age"].astype(float)

print("\nData types after conversion:")
print(df.dtypes)


# 4. Filtering
line("4. FILTERING")

females_first = df[
    (df["Sex"] == "female") &
    (df["Pclass"] == 1)
]

print("First-class female passengers:")
print(len(females_first))

children_survived = df[
    (df["Age"] < 12) &
    (df["Survived"])
]

print("\nChildren who survived:")
print(len(children_survived))

print(children_survived[
    ["Name", "Age", "Pclass"]
].head())


# 5. Sorting
line("5. SORTING")

print("Top 5 highest fares:")
print(
    df.sort_values("Fare", ascending=False)
    [["Name", "Pclass", "Fare"]].head()
)

print("\nOldest 5 passengers:")
print(
    df.sort_values("Age", ascending=False)
    [["Name", "Age"]].head()
)


# 6. Grouping and aggregation
line("6. GROUPING & AGGREGATION")

print("Survival rate by sex:")
print(
    df.groupby("Sex", observed=True)["Survived"]
    .mean().round(3)
)

print("\nSurvival rate by class:")
print(
    df.groupby("Pclass", observed=True)["Survived"]
    .mean().round(3)
)

print("\nClass-wise summary:")

summary = df.groupby("Pclass", observed=True).agg(
    passengers=("PassengerId", "count"),
    avg_age=("Age", "mean"),
    avg_fare=("Fare", "mean"),
    max_fare=("Fare", "max")
).round(2)

print(summary)

print("\nSurvival rate by Sex and Class:")
print(
    df.pivot_table(
        values="Survived",
        index="Sex",
        columns="Pclass",
        aggfunc="mean",
        observed=True
    ).round(3)
)


# 7. NumPy vs Python loop
line("7. NUMPY VECTORISED vs PYTHON LOOP")

# Add 10% tax to every fare
fares = np.tile(df["Fare"].to_numpy(), 1000)

print("Number of values:", len(fares))

# Python loop
start = time.perf_counter()

loop_result = []

for f in fares:
    loop_result.append(f * 1.10)

loop_time = time.perf_counter() - start

# NumPy vectorised calculation
start = time.perf_counter()

vector_result = fares * 1.10

numpy_time = time.perf_counter() - start

print("\nPython loop time:", loop_time)
print("NumPy time:", numpy_time)

if numpy_time > 0:
    print(
        "Python loop time / NumPy time:",
        round(loop_time / numpy_time, 2)
    )

print(
    "Results identical:",
    np.allclose(loop_result, vector_result)
)


# 8. Save cleaned dataset
line("8. SAVING DATA")

df.to_csv("titanic_cleaned.csv", index=False)

print("Cleaned dataset saved successfully!")