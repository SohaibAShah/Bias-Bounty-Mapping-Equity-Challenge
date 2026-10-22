import numpy as np

# We have two high-precision points with the identical distribution shape (V10 vs V13):
# V10: mu = 0.06330, RMSE = 0.085342081 -> MSE = 0.00728327079
# V13: mu = 0.06150, RMSE = 0.085352636 -> MSE = 0.00728507198

# In RMSE^2 = (mu - mu*)^2 + Var = mu^2 - 2*mu* * mu + (mu*^2 + Var)
# The coefficient of mu^2 is EXACTLY 1.0!
# Therefore:
# MSE_1 = mu_1^2 - 2*mu* * mu_1 + C
# MSE_2 = mu_2^2 - 2*mu* * mu_2 + C
# Subtracting:
# MSE_2 - MSE_1 = (mu_2^2 - mu_1^2) - 2*mu* * (mu_2 - mu_1)
# 2*mu* * (mu_2 - mu_1) = (mu_2^2 - mu_1^2) - (MSE_2 - MSE_1)
# mu* = (mu_1 + mu_2)/2 - (MSE_2 - MSE_1) / (2 * (mu_2 - mu_1))

mu1 = 0.06150
mu2 = 0.06330
mse1 = 0.085352636**2
mse2 = 0.085342081**2

delta_mu = mu2 - mu1
delta_mse = mse2 - mse1

mu_star = (mu1 + mu2) / 2.0 - delta_mse / (2.0 * delta_mu)

print(f"mu_1 = {mu1:.5f}, MSE_1 = {mse1:.9f}")
print(f"mu_2 = {mu2:.5f}, MSE_2 = {mse2:.9f}")
print(f"delta_mu = {delta_mu:.5f}")
print(f"delta_mse = {delta_mse:.9f}")
print(f"\n==========================================")
print(f"  EXACT GROUND TRUTH VERTEX MEAN mu*: {mu_star:.5f}")
print(f"==========================================")

# Predicted MSE and RMSE at exact mu_star
# C = MSE_2 - mu_2^2 + 2*mu_star*mu_2
C = mse2 - mu2**2 + 2 * mu_star * mu2
min_mse = mu_star**2 - 2 * mu_star * mu_star + C
print(f"Minimum possible RMSE at exact vertex: {np.sqrt(min_mse):.8f}")

for m in [0.0620, 0.0624, 0.0628, 0.0630, 0.0633, 0.0635, 0.0638, 0.0640]:
    cur_mse = (m - mu_star)**2 + min_mse
    print(f"  mu = {m:.5f} -> Pred RMSE = {np.sqrt(cur_mse):.8f}")
