import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set display options
pd.set_option('display.max_columns', 25)
pd.set_option('display.width', 200)

DATA_PATH = os.path.join('data', 'raw', 'factory_sensor_simulator_2040.csv')
# Fast preview for big files
df = pd.read_csv(DATA_PATH, low_memory=False, nrows=100000)  # Preview first 100k rows for speed

print("\nShape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nSample rows:")
print(df.head(3))

# Missing values summary
print("\nMISSING VALUES (count per column):")
print(df.isnull().sum())

# Target distribution - Failure_Within_7_Days
if 'Failure_Within_7_Days' in df.columns:
    print("\nFailure_Within_7_Days value counts:")
    print(df['Failure_Within_7_Days'].value_counts())
    sns.countplot(x='Failure_Within_7_Days', data=df)
    plt.title("Failure Within 7 Days Distribution")
    plt.show()

# Machine types analysis
if 'Machine_Type' in df.columns:
    print("\nTop 10 Machine Types:")
    print(df['Machine_Type'].value_counts().head(10))
    plt.figure(figsize=(10,4))
    df['Machine_Type'].value_counts().head(15).plot(kind='bar')
    plt.title("Top 15 Machine Types")
    plt.xlabel("Machine Type")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Numeric feature histograms (sample up to 50k rows for visualization speed)
numeric_cols = df.select_dtypes(include='number').columns
df_sample = df[numeric_cols].sample(n=min(50000, len(df)), random_state=42)
df_sample.hist(figsize=(15,10), bins=30)
plt.tight_layout()
plt.show()

# Correlation with targets
corr = df[numeric_cols].corr()
target_col = 'Failure_Within_7_Days'
if target_col in corr.columns:
    print("\nTop features correlated with Failure_Within_7_Days:")
    print(corr[target_col].sort_values(key=abs, ascending=False).drop(target_col).head(10))

# BONUS: Distribution of Remaining Useful Life (the regression target)
if 'Remaining_Useful_Life_days' in df.columns:
    plt.figure(figsize=(8,4))
    sns.histplot(df['Remaining_Useful_Life_days'], bins=50, kde=True)
    plt.title("Distribution of Remaining Useful Life (days)")
    plt.show()