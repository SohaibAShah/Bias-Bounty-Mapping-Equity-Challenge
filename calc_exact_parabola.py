import numpy as np

# We have:
# Sub 3: mu = 0.1100, RMSE = 0.097639206 -> MSE = 0.00953341
# Sub 4: mu = 0.0839, RMSE = 0.088137441 -> MSE = 0.00776821
# Sub 5 (V4): mu = 0.0633, RMSE = 0.085397152 -> MSE = 0.00729267

mus = np.array([0.1100, 0.0839, 0.0633])
mses = np.array([0.097639206**2, 0.088137441**2, 0.085397152**2])

# Fit parabola MSE = a * mu^2 + b * mu + c
# Note: In theoretical MSE = (mu - mu*)^2 + Var = mu^2 - 2*mu**mu + (mu*^2 + Var), so a should be approximately 1.0!
poly = np.polyfit(mus, mses, 2)
a, b, c = poly
vertex = -b / (2 * a)

print(f"Fitted polynomial: {a:.4f} * mu^2 + {b:.4f} * mu + {c:.6f}")
print(f"Theoretical 'a' is 1.0, fitted 'a' is: {a:.4f}")
print(f"Calculated exact vertex mean mu*: {vertex:.5f}")

min_mse = np.polyval(poly, vertex)
print(f"Predicted minimum RMSE at vertex: {np.sqrt(min_mse):.6f}")

for test_mu in [0.0600, 0.0610, 0.0620, 0.0625, 0.0630, 0.0633, 0.0635, 0.0640, 0.0650]:
    pred_rmse = np.sqrt(np.polyval(poly, test_mu))
    print(f"  mu = {test_mu:.4f} -> Pred RMSE = {pred_rmse:.6f}")
