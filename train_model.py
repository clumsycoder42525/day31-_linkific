import pickle
import os
import numpy as np
from sklearn.linear_model import LinearRegression

# ===============================
# Create model folder if not exists
# ===============================
os.makedirs("model", exist_ok=True)

# Sample data (hours studied vs score)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape(-1, 1)
y = np.array([35, 40, 50, 55, 60, 65, 70, 80, 85])

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained & saved successfully at model/model.pkl")
