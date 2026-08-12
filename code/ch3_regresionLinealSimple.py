import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


## Generating a random dataset
np.random.seed(42)
x = np.random.randn(100)
y = 2 * x + np.random.randn(100) * 1

## Simple linear regression
# Y = A + B * X

x_mean = np.mean(x)
y_mean = np.mean(y)


B = np.sum((x[:] - x_mean) * (y[:] - y_mean)) / np.sum((x[:] - x_mean) ** 2)
A = y_mean - B * x_mean
RSS = np.sum((y[:] - (A + B * x[:])) ** 2)
RSE = np.sqrt(RSS / (len(x) - 2)) ## $\sigma^2$ (Varianza residual)
print(f"A = {A}, B = {B }")

SE_B = RSE / np.sqrt(np.sum((x[:] - x_mean) ** 2))
SE_A = RSE * np.sqrt(1 / len(x) + x_mean ** 2 / np.sum((x[:] - x_mean) ** 2))   
print(f"Standard error of the slope (B): {SE_B}")
print(f"Standard error of the intercept (A): {SE_A}")
print(f"95% confidence")
print(f"A -> [{A-2*SE_A} ,{A+2*SE_A}]")
print(f"B -> [{B-2*SE_B} ,{B+2*SE_B}]")

# t-statistic
t_A = (A-0) / SE_A
print(f"t-statistic for A: {t_A}")
t_B = (B-0) / SE_B
print(f"t-statistic for B: {t_B}")

p_value_A = 2 * (1-stats.t.cdf(np.abs(t_A), df=len(x)-2))
p_value_B = 2 * (1-stats.t.cdf(np.abs(t_B), df=len(x)-2))
print(f"p-value for A: {p_value_A}")
print(f"p-value for B: {p_value_B}")

# R-squared
TSS = np.sum((y[:] - y_mean) ** 2)
RSS = np.sum((y[:] - (A + B * x[:])) ** 2)
R_squared = 1 - (RSS / TSS)
print(f"R-squared: {R_squared}")

# Correlation coefficient
Cor_XY = np.sum((x- x_mean) * (y- y_mean)) / \
np.sqrt(np.sum((x- x_mean)**2) * np.sum((y- y_mean)**2))

print(f"Correlation coefficient: {Cor_XY}")

y_pred = A + B * x
fig , ax = plt.subplots()
ax.scatter(x, y, color='blue', label='Data points')
ax.plot(x, y_pred, color='red', label='Regression line')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_title('Simple Linear Regression')
ax.legend()
ax.grid()
plt.show()

