import pandas as pd
import numpy as np

data = pd.read_csv("data/quarterly.csv",
                   parse_dates=["observation_date"],
                   index_col="observation_date")

target = data["delinquency"]
predictors = data.drop(columns="delinquency")

results = {}
for lag in [0, 1, 2, 4, 6, 8]:
    results[f"lag_{lag}"] = predictors.shift(lag).corrwith(target)

print(pd.DataFrame(results).round(2))
print()

LAG = 6

frame = pd.concat([target, predictors.shift(LAG)], axis=1).dropna()
y = frame["delinquency"].values
names = list(frame.columns[1:])
X = np.column_stack([np.ones(len(frame)), frame[names].values])

beta = np.linalg.lstsq(X, y, rcond=None)[0]
resid = y - X @ beta

n, k = X.shape
sigma2 = resid @ resid / (n - k)
se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
t_stats = beta / se

r2 = 1 - (resid @ resid) / ((y - y.mean()) ** 2).sum()
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k)

out = pd.DataFrame({"coef": beta, "std_err": se, "t": t_stats},
                   index=["const"] + names).round(3)
print(out)
print(f"n = {n}   R2 = {r2:.3f}   adj R2 = {adj_r2:.3f}")
naive_all = target.shift(LAG).loc[frame.index].values

split = int(len(frame) * 0.7)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

beta_train = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
pred_model = X_test @ beta_train
pred_naive = naive_all[split:]

def rmse(actual, pred):
    return np.sqrt(((actual - pred) ** 2).mean())

print()
print("Test period:", frame.index[split].date(), "to", frame.index[-1].date())
print(f"Model RMSE: {rmse(y_test, pred_model):.3f}")
print(f"Naive RMSE: {rmse(y_test, pred_naive):.3f}")
dy = target - target.shift(LAG)
frame2 = pd.concat([dy.rename("dy"), predictors.shift(LAG)], axis=1).dropna()

y2 = frame2["dy"].values
X2 = np.column_stack([np.ones(len(frame2)), frame2[names].values])

split2 = int(len(frame2) * 0.7)
beta2 = np.linalg.lstsq(X2[:split2], y2[:split2], rcond=None)[0]
pred2 = X2[split2:] @ beta2
zero = np.zeros(len(y2) - split2)

print()
print(f"Change model RMSE: {rmse(y2[split2:], pred2):.3f}")
print(f"No-change RMSE:    {rmse(y2[split2:], zero):.3f}")
X3 = np.column_stack([np.ones(len(frame2)), frame2["lending_standards"].values])
beta3 = np.linalg.lstsq(X3[:split2], y2[:split2], rcond=None)[0]
pred3 = X3[split2:] @ beta3
print(f"Lending-only RMSE: {rmse(y2[split2:], pred3):.3f}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

corr_table = pd.DataFrame(results)
lags = [0, 1, 2, 4, 6, 8]

fig, ax = plt.subplots(figsize=(8, 5))
for name in corr_table.index:
    ax.plot(lags, corr_table.loc[name], marker="o", label=name)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("Quarters of lag")
ax.set_ylabel("Correlation with delinquency")
ax.set_title("Only lending standards strengthens with lag")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("lead_lag.png", dpi=150)
print("saved lead_lag.png")
test_dates = frame2.index[split2:]
actual_level = target.loc[test_dates]
base_level = target.shift(LAG).loc[test_dates]

fig2, ax2 = plt.subplots(figsize=(9, 5))
ax2.plot(test_dates, actual_level, color="black", linewidth=2, label="Actual")
ax2.plot(test_dates, base_level + pred3, linestyle="--", label="Model (lending standards)")
ax2.plot(test_dates, base_level, linestyle=":", label="Naive (no change)")

ax2.set_ylabel("Delinquency rate (%)")
ax2.set_title("Out-of-sample: the model drifts, the naive forecast tracks")
ax2.legend()
fig2.tight_layout()
fig2.savefig("forecast_test.png", dpi=150)
print("saved forecast_test.png")
