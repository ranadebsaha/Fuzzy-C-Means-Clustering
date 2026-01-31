import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

data_points = np.array([
    [0.2, 0.4, 0.6],
    [0.4, 0.3, 0.8],
    [0.8, 0.2, 0.5],
    [0.9, 0.5, 0.4],
    [0.6, 0.6, 0.6],
    [0.3, 0.4, 0.5],
    [0.7, 0.6, 0.5],
    [0.2, 0.5, 0.3],
    [0.3, 0.6, 0.8],
    [0.8, 0.3, 0.1]
])

C = 2
g = 2.0
epsilon = 0.001
max_iter = 100

n_points = data_points.shape[0]
n_dim = data_points.shape[1]

np.random.seed(42)
U = np.random.rand(n_points, C)
U = U / np.sum(U, axis=1, keepdims=True)

def update_centers(U, data, g):
    um = U ** g
    numerator = np.dot(um.T, data)
    denominator = np.sum(um.T, axis=1, keepdims=True)
    return numerator / denominator

def update_membership(data, centers, g):
    temp_U = np.zeros((n_points, C))
    for i in range(n_points):
        for j in range(C):
            dist_ij = np.linalg.norm(data[i] - centers[j])
            sum_k = 0.0
            for k in range(C):
                dist_ik = np.linalg.norm(data[i] - centers[k])
                if dist_ik == 0:
                    dist_ik = 1e-10
                sum_k += (dist_ij / dist_ik) ** (2 / (g - 1))
            temp_U[i][j] = 1.0 / sum_k
    return temp_U

print("Starting Iterations...")
for iteration in range(max_iter):
    U_old = U.copy()
    centers = update_centers(U, data_points, g)
    U = update_membership(data_points, centers, g)
    diff = np.linalg.norm(U - U_old)
    if diff < epsilon:
        print(f"Converged at iteration {iteration+1}")
        break

print("\nFinal Cluster Centers (x, y, z):")
for i, center in enumerate(centers):
    print(f"Cluster {i+1}: {np.round(center, 4)}")

print("\nFinal Membership Matrix (Probability of belonging to Cluster 1 vs Cluster 2):")
print("        [Cluster 1  Cluster 2]")
for i, row in enumerate(U):
    print(f"Point {i+1:02d}: {np.round(row, 4)}")

print("\nHard Clustering Result (Highest Membership):")
results = np.argmax(U, axis=1) + 1
print(results)




