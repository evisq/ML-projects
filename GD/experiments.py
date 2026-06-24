import numpy as np
from scipy.sparse.linalg import svds

X = np.array([[1, 1, 2], [3, 3, 6], [6, 6, 12]])
U, S, VT = svds(X)

print(U)
print(S)
print(VT)
print(U @ np.diag(S) @ VT)