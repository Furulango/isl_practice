import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


## Generating a random dataset
np.random.seed(42)
n_samples = 100
X1 = np.random.randn(n_samples)
X2 = np.random.randn(n_samples)
X3 = np.random.randn(n_samples)

# epsilon
noise = np.random.randn(n_samples) * 0.5

Y = 15 + 3 * X1 + 2 * X2 - 1.5 * X3 + noise

## Multiple linear regression
ones = np.ones((n_samples,1))
X = np.column_stack((ones, X1, X2, X3))

B = np.linalg.inv(X.T @ X) @ X.T @ Y
 
RSS = np.sum((Y - X @ B) ** 2) # RSS = Residual Sum of Squares
RSE = np.sqrt(RSS / (len(X) - 3 - 1))  # Degrees of freedom = n_samples - n_features - 1

var_B = RSE ** 2 * np.linalg.inv(X.T @ X)
SE_B = np.sqrt(np.diag(var_B))

# t-statistic and p-value for each coefficient
t_stats = B / SE_B
p_values = 2 * stats.t.sf(np.abs(t_stats), df=len(X) - 3 - 1) # se usa sf por el desborde de punto flotante

# R-squared
TSS = np.sum((Y - np.mean(Y)) ** 2) #TSS = Total Sum of Squares
R_squared = 1 - (RSS / TSS) 
# Correlation coefficient
cor_XY = np.sqrt(R_squared) # a diferencia de una regrsion lineal simple, en una regresion lineal multiple no se puede calcular el coeficiente de correlacion entre Y y cada X individualmente, ya que hay mas de una variable independiente. Sin embargo, se puede calcular el coeficiente de determinación (R-squared) que indica la proporción de la varianza en la variable dependiente que es predecible a partir de las variables independientes.

df = pd.DataFrame({
    'Coefficient': B,
    'Standard Error': SE_B,
    't-statistic': t_stats,
    'p-value': p_values
}, index=['Intercept', 'X1', 'X2', 'X3'],
)  

print(df)

print(f"R-squared: {R_squared}")
print(f"Correlation coefficient: {cor_XY}")
print(f"Residual Standard Error (RSE): {RSE}")



Y_pred = X @ B

fig, axes = plt.subplots(2, 2, figsize=(12, 10))


predictors = [X1, X2, X3]
names = ['X1', 'X2', 'X3']
flat_axes = axes.flatten() # Aplatana la matriz (2,2) a una lista de 4 ejes

for i in range(3):
    ax = flat_axes[i]
    ax.scatter(predictors[i], Y, color='darkgreen', alpha=0.7, edgecolors='k')
    ax.set_xlabel(names[i])
    ax.set_ylabel('Y')
    ax.set_title(f'{names[i]} vs Y')
    ax.grid(True)

ax4 = flat_axes[3]
ax4.scatter(
    Y, Y_pred, color='blue', edgecolors='k', alpha=0.7, label='Observaciones'
)
ax4.plot(
    [Y.min(), Y.max()],
    [Y.min(), Y.max()],
    'r--',
    lw=2,
    label='Ideal ($Y = \hat{Y}$)',
)

ax4.set_xlabel('Valores Reales ($Y$)')
ax4.set_ylabel('Valores Predichos ($\hat{Y}$)')
ax4.set_title('Real vs. Predicho')
ax4.legend()
ax4.grid(True)

plt.suptitle('Diagnóstico de Regresión Múltiple', fontsize=14)
plt.tight_layout()
plt.show()