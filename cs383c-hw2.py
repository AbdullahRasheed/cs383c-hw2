import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

A = np.matrix([])

while True :
    print('Input a 2x2 matrix splitting lines with ";". For example, "a b; c d"')

    A = np.matrix((input()))

    if A.shape != (2,2) :
        print("Only 2x2 matrices are allowed.")
    else :
        break

eigvals, eigvecs = np.linalg.eig(A)
print(eigvals)

ATA = np.matmul(A.T, A)

eigvals, eigvecs = np.linalg.eig(ATA)

indices_sorted = np.argsort(eigvals)[::-1]
singular_vals = np.sqrt(eigvals[indices_sorted])
V = eigvecs[:, indices_sorted]

Sigma = np.diag(singular_vals)

u1 = np.matmul(A, V[:, 0]) / singular_vals[0]

if np.isclose(singular_vals[1], 0.0):
    u2 = np.array([-u1[1], u1[0]])
else:
    u2 = np.matmul(A, V[:, 1]) / singular_vals[1]
    u2 = u2 / np.linalg.norm(u2)

def to_column_vector(x):
    return np.array(x).ravel()

u1 = to_column_vector(u1)
u2 = to_column_vector(u2)
U_pre = np.column_stack((u1, u2))

U_pre = np.column_stack((u1, u2))

column_norms = np.linalg.norm(U_pre, axis=0)

U = U_pre / column_norms

def minimize_minus_signs(U, V):
    U_new = U.copy()
    V_new = V.copy()
    n = U.shape[1]

    for i in range(n):
        col_u = U[:, i]
        col_v = V[:, i]

        neg_count_orig = np.sum(col_u < 0) + np.sum(col_v < 0)
        neg_count_flipped = np.sum(-col_u < 0) + np.sum(-col_v < 0)

        if neg_count_flipped < neg_count_orig:
            U_new[:, i] = -col_u
            V_new[:, i] = -col_v

    return U_new, V_new

U, V = minimize_minus_signs(U, V)

print("Verifying...")

v_dot = np.dot(V[:, 0].ravel(), V[:, 1])

if np.isclose(v_dot, 0.0) :
    print("V has orthogonal columns: OK")
else : print("V has orthogonal columns: FAIL")

u_dot = np.dot(U[:, 0].ravel(), U[:, 1])

if np.isclose(u_dot, 0.0) :
    print("U has orthogonal columns: OK")
else : print("U has orthogonal columns: FAIL")

v_norm1 = np.linalg.norm(V[:, 0])
v_norm2 = np.linalg.norm(V[:, 1])

if np.isclose(v_norm1, 1.0) and np.isclose(v_norm2, 1.0) :
    print("V has normalized columns: OK")
else : print("V has normalized columns: FAIL")

u_norm1 = np.linalg.norm(U[:, 0])
u_norm2 = np.linalg.norm(U[:, 1])

if np.isclose(u_norm1, 1.0) and np.isclose(u_norm2, 1.0) :
    print("U has normalized columns: OK")
else : print("U has normalized columns: FAIL")

USVT = np.matmul(U, np.matmul(Sigma, V.T))
print(f"USV^T = \n{USVT}\n")

if np.allclose(A, USVT) :
    print("A = USV^T: OK")
else : print("A = USV^T: FAIL")

print()
print("Final output:")
print()

print(f"A = \n{A}")
print()
print(f"U = \n{U}")
print()
print(f"S = \n{Sigma}")
print()
print(f"V^T = \n{V.T}")

print(f"1-norm of A: {np.linalg.norm(A, 1)}")
print(f"2-norm of A: {np.linalg.norm(A, 2)}")
print(f"infinity-norm of A: {np.linalg.norm(A, np.inf)}")
print(f"Frobenius norm of A: {np.linalg.norm(A, 'fro')}")

# Plotting

width = 2 * singular_vals[0].item()
height = 2 * singular_vals[1].item()

angle = np.degrees(np.arctan2(U[1, 0], U[0, 0]))

fig, ax = plt.subplots()

ellipse = Ellipse(xy=(0, 0), width=width, height=height, angle=angle,
                  edgecolor='purple', fc='none', lw=2, linestyle='--')

ax.add_patch(ellipse)

theta = np.linspace(0, 2 * np.pi, 200)
x_circle = np.cos(theta)
y_circle = np.sin(theta)
ax.plot(x_circle, y_circle, color='blue', linestyle='--', label='Unit Circle')

def plot_vec(x,y, c="blue"):
    ax.quiver(0, 0, x, y, scale_units='xy', scale=1, color=c)

    offset = 0.3
    ax.text(x + offset * np.sign(x), y + offset * np.sign(y), f"({x:.3f}, {y:.3f})", fontsize=6, color='black', ha='left', va='bottom',
            bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7))

v1 = V[:, 0]
v2 = V[:, 1]

plot_vec(v1[0].item(), v1[1].item())
plot_vec(v2[0].item(), v2[1].item())

u1 = U[:, 0]
u2 = U[:, 1]

plot_vec(singular_vals[0].item()*u1[0].item(), singular_vals[0].item()*u1[1].item(), c="purple")
plot_vec(singular_vals[1].item()*u2[0].item(), singular_vals[1].item()*u2[1].item(), c="purple")

ax.set_aspect('equal')
limit = max(width, height, 1) * 1.2/2
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.grid(True)
plt.show()