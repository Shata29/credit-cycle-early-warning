import pandas as pd

files = ["delinquency", "lending_standards", "credit_spread",
         "yield_curve", "unemployment", "industrial_production"]

quarterly = {}

for name in files:
    df = pd.read_csv(f"data/{name}.csv", parse_dates=["observation_date"])
    df = df.set_index("observation_date")
    quarterly[name] = df.resample("QS").mean().iloc[:, 0]

data = pd.DataFrame(quarterly)
data = data.dropna()

print(data.shape)
print(data.head())
data.to_csv("data/quarterly.csv")
print("saved")
