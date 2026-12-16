import pandas as pd

df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("First 5 Messages:")
print(df.head())

print("\nMessage Counts:")
print(df["label"].value_counts())

print("\nTotal Messages:", len(df))
