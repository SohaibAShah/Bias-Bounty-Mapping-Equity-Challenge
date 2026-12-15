import pandas as pd
import numpy as np

# Load test_physical_composite results
from test_physical_composite import phys_composite, df, v14, u_class, r_class, tribal, non_tribal

y14 = v14["coverage_gap_score"].values
corr = np.corrcoef(phys_composite, y14)[0, 1]
print(f"Correlation between Physical Composite and V14: {corr:.4f}")

# Scale physical composite to mean 0.06290
scale = 0.06290 / phys_composite.mean()
p_scaled = phys_composite * scale

# Blend at various weights
for w in [0.05, 0.10, 0.15, 0.20]:
    blend = (1.0 - w) * y14 + w * p_scaled
    # Re-normalize mean
    blend = blend * (0.06290 / blend.mean())
    ru = blend[r_class].mean() / blend[u_class].mean()
    tr = blend[tribal].mean() / blend[non_tribal].mean()
    print(f"Weight {w:.2f} Physical + {1-w:.2f} V14: Mean={blend.mean():.5f}, Std={blend.std():.5f}, Rural/Urban={ru:.3f}x, Tribal={tr:.3f}x")
