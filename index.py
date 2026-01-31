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





cluster_assignments = np.argmax(U, axis=1)

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

cluster_colors = ['#1f77b4', '#2ca02c'] 

def get_sphere_coordinates(center, radius):
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z

for i in range(C):

    points_in_cluster = data_points[cluster_assignments == i]
    ax.scatter(points_in_cluster[:, 0],
               points_in_cluster[:, 1],
               points_in_cluster[:, 2],
               c=cluster_colors[i],
               marker='o', s=60, 
               label=f'Cluster {i+1} Points')
    
    current_center = centers[i]
    max_dist = 0 
    
    for point in points_in_cluster:
     
        ax.plot([point[0], current_center[0]], 
                [point[1], current_center[1]], 
                [point[2], current_center[2]], 
                c=cluster_colors[i], alpha=0.3)
        
        dist = np.linalg.norm(point - current_center)
        if dist > max_dist:
            max_dist = dist

    sphere_X, sphere_Y, sphere_Z = get_sphere_coordinates(current_center, max_dist * 1.1)
    
    ax.plot_wireframe(sphere_X, sphere_Y, sphere_Z, 
                      color=cluster_colors[i], 
                      alpha=0.1, 
                      linewidth=1)

ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2],
           c='red', marker='X', s=200, linewidth=3,
           label='Centroids')

ax.set_xlabel('X Axis')
ax.set_ylabel('Y Axis')
ax.set_zlabel('Z Axis')
ax.set_title('Fuzzy C-Means: 3D Spherical Boundaries')
ax.legend()

plt.show()





# labels = np.argmax(U, axis=1)
# fig, ax = plt.subplots(figsize=(8, 6))
# colors = ['#1f77b4', '#ff7f0e']

# for i in range(C):
    
#     points = data_points[labels == i]
    
#     ax.scatter(points[:, 0], points[:, 1], 
#                c=colors[i], 
#                s=100, 
#                label=f'Cluster {i+1} Points',
#                alpha=0.7, edgecolors='black')

#     circle = plt.Circle((centers[i, 0], centers[i, 1]), 0.3, 
#                         color=colors[i], alpha=0.1)
#     ax.add_patch(circle)

# ax.scatter(centers[:, 0], centers[:, 1], 
#            c='red', marker='X', s=200, linewidths=3, 
#            label='Cluster Centers')

# for i, txt in enumerate(range(1, 11)):
#     ax.annotate(f"P{txt}", (data_points[i, 0]+0.02, data_points[i, 1]))

# ax.legend()
# ax.set_title('Fuzzy C-Means: 2D Projection (X vs Y)')
# ax.set_xlabel('X Coordinate')
# ax.set_ylabel('Y Coordinate')
# ax.grid(True, linestyle='--', alpha=0.6)

# plt.show()