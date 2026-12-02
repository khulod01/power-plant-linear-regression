import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# 1) Load the data
df = pd.read_excel("data/Folds5x2_pp.xlsx", sheet_name=0)
print("Rows and columns:", df.shape)

# 2) One input (temperature) and one output (power)
x = df["AT"]
y = df["PE"]

# 3) Split: 80% train, 20% test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# 4) Correlation r (on the training data)
x_mean = x_train.mean()
y_mean = y_train.mean()
Sxy = ((x_train - x_mean) * (y_train - y_mean)).sum()
Sxx = ((x_train - x_mean) ** 2).sum()
Syy = ((y_train - y_mean) ** 2).sum()
r = Sxy / np.sqrt(Sxx * Syy)
print("r =", round(r, 3))

# 5) The line: a1 = Sxy/Sxx , a0 = y_mean - a1*x_mean
a1 = Sxy / Sxx
a0 = y_mean - a1 * x_mean
print("PE =", round(a0, 2), "+", round(a1, 3), "* AT")

# 6) Predict the test data
y_pred = a0 + a1 * x_test

# 7) Evaluate
errors = y_test - y_pred
n = len(y_test)
SSres = (errors ** 2).sum()
SStot = ((y_test - y_test.mean()) ** 2).sum()
R2 = 1 - SSres / SStot
RMSE = np.sqrt(SSres / n)
MAE = errors.abs().sum() / n
print("R2 =", round(R2, 3))
print("RMSE =", round(RMSE, 2))
print("MAE =", round(MAE, 2))

# 8) Small example by hand: the first 5 hours (same formulas)
ex = df.head(5)
ex_x = ex["AT"]
ex_y = ex["PE"]
ex_a1 = ((ex_x - ex_x.mean()) * (ex_y - ex_y.mean())).sum() / ((ex_x - ex_x.mean()) ** 2).sum()
ex_a0 = ex_y.mean() - ex_a1 * ex_x.mean()
print("\nExample (5 hours): PE =", round(ex_a0, 2), "+", round(ex_a1, 3), "* AT")

# 9) Plot the results and save them as results.png
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

left.scatter(x_test, y_test, s=5, alpha=0.4, label="Test data")
line_x = np.linspace(x.min(), x.max(), 100)
left.plot(line_x, a0 + a1 * line_x, color="red", label="PE = 497.15 - 2.177 AT")
left.set_xlabel("Temperature AT (°C)")
left.set_ylabel("Power output PE (MW)")
left.set_title("Regression line on the test data")
left.legend()

right.scatter(y_test, y_pred, s=5, alpha=0.4)
right.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
right.set_xlabel("Actual PE (MW)")
right.set_ylabel("Predicted PE (MW)")
right.set_title("Actual vs predicted (R² = " + str(round(R2, 2)) + ")")

plt.tight_layout()
plt.savefig("results.png", dpi=120)
print("Saved results.png")
