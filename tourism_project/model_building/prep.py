import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# Load the dataset directly from the repository data folder
df = pd.read_csv(DATA_PATH)
print("Raw shape:", df.shape)

# Remove unnecessary columns (row index from the CSV export and the customer identifier)
drop_cols = [c for c in df.columns if c.startswith("Unnamed")] + ["CustomerID"]
df = df.drop(columns=drop_cols)

# Fix inconsistent category labels
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing values (guards future data refreshes)
num_cols = df.select_dtypes(include="number").columns.drop(TARGET)
cat_cols = df.select_dtypes(include="object").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])
print("Cleaned shape:", df.shape)

# Split features/target; stratify keeps the buyer ratio consistent across splits
X = df.drop(columns=[TARGET])
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save splits locally; the workflow uploads them as an artifact for the next job
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"Train: {Xtrain.shape}, Test: {Xtest.shape}")
print("Data prepared: train/test splits written.")
