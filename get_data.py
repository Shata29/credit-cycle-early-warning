import pandas as pd
url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DRBLACBS"
df = pd.read_csv(url)
print(df.head())
series = {
    "delinquency": "DRBLACBS",
    "lending_standards": "DRTSCILM",
    "hy_spread": "BAMLH0A0HYM2",
    "yield_curve": "T10Y2Y",
    "unemployment": "UNRATE",
    "industrial_production": "INDPRO",
}
for name, code in series.items():
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    df = pd.read_csv(url)
    df.to_csv(f"data/{name}.csv", index=False)
    print(name, df.shape)
hy = pd.read_csv("data/hy_spread.csv")
print(hy.head(2))
print(hy.tail(2))
import pandas as pd

series = {
    "delinquency": "DRBLACBS",
    "lending_standards": "DRTSCILM",
    "credit_spread": "BAA10Y",
    "yield_curve": "T10Y2Y",
    "unemployment": "UNRATE",
    "industrial_production": "INDPRO",
}

for name, code in series.items():
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    df = pd.read_csv(url)
    df.to_csv(f"data/{name}.csv", index=False)
    print(name, df.shape)
