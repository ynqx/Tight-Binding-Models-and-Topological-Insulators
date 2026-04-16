
import numpy as np
from scipy.linalg import ishermitian
import matplotlib.pyplot as plt

def ssh_hamiltonian_obc(N, v, w): #N is number of unit cells
    H = np.zeros((2*N,2*N), dtype="complex")
    for n in range(N):

        H[2*n+1, 2*n] = -v
        H[2*n, 2*n+1] = -np.conj(v)

        if n < N-1:
            H[2*n+2, 2*n+1] = -w
            H[2*n+1, 2*n+2] = -np.conj(w)

    if np.conj(v) == v and np.conj(w) == w:
        return H.real
    else:
        return H
    
def ssh_hamiltonian_pbc(N, v, w):
    H = np.zeros((2*N, 2*N), dtype=complex)
    for n in range(N):

        H[2*n+1, 2*n] = -v
        H[2*n, 2*n+1] = -np.conj(v)

        H[2*((n+1) % N), 2*n+1] = -w
        H[2*n+1, 2*((n+1) % N)] = -np.conj(w)

    if np.conj(v) == v and np.conj(w) == w:
        return H.real
    else:
        return H


N = 100
w = 1.0
ratios = [0.5, 1, 2]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, ratio in zip(axes, ratios):
    v = ratio * w
    E_pbc = np.sort(np.linalg.eigvalsh(ssh_hamiltonian_pbc(N, v, w)))
    ax.plot(range(len(E_pbc)), E_pbc, 'bo', markersize=3)
    ax.set_xlabel('Eigenvalue index')
    ax.set_ylabel('Energy')
    ax.set_title(f'v/w = {ratio}')
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

plt.suptitle(f'SSH Band Structure (PBC, N={N} unit cells)', fontsize=14)
plt.tight_layout()
plt.savefig('task2a_ssh_band_structure.png', dpi=150)
plt.show()


N3 = 50
w3 = 1.0
ratios3 = [0.5, 1, 2]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, ratio in zip(axes, ratios3):
    v3 = ratio * w3
    E_obc = np.sort(np.linalg.eigvalsh(ssh_hamiltonian_obc(N3, v3, w3)))
    ax.plot(range(len(E_obc)), E_obc, 'go', markersize=3)
    ax.set_xlabel('Eigenvalue index')
    ax.set_ylabel('Energy')
    ax.set_title(f'v/w = {ratio}')
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

plt.suptitle(f'SSH Energy Spectrum (OBC, N={N3} unit cells)', fontsize=14)
plt.tight_layout()
plt.savefig('task3a_obc_spectrum.png', dpi=150)
plt.show()

v3b = 0.5
E_obc_topo, V_obc_topo = np.linalg.eigh(ssh_hamiltonian_obc(N3, v3b, w3))
zero_threshold = 1e-10
zero_indices = np.where(np.abs(E_obc_topo) < zero_threshold)[0]
print(f"\nTask 3b: For v/w = 0.5 (w > v), number of zero-energy states: {len(zero_indices)}")
print(f"Their energies: {E_obc_topo[zero_indices]}")

fig, axes = plt.subplots(1, len(zero_indices), figsize=(7 * len(zero_indices), 5))
if len(zero_indices) == 1:
    axes = [axes]
sites = np.arange(2 * N3)

for i, idx in enumerate(zero_indices):
    psi = V_obc_topo[:, idx]
    prob = np.abs(psi)**2
    axes[i].bar(sites, prob, color='steelblue', alpha=0.8)
    axes[i].set_xlabel('Site index')
    axes[i].set_ylabel(r'$|\psi|^2$')
    axes[i].set_title(f'Zero-energy state {i+1}, E = {E_obc_topo[idx]:.2e}')
    axes[i].grid(True, alpha=0.3)

plt.suptitle(f'Edge State Wavefunctions (OBC, v={v3b}, w={w3}, N={N3})', fontsize=14)
plt.tight_layout()
plt.savefig('task3c_edge_wavefunctions.png', dpi=150)
plt.show()


def disorder_matrix(N, W):
    """H_disorder with epsilon drawn from uniform[-W, W] on each site."""
    dim = 2 * N
    epsilon = np.random.uniform(-W, W, size=dim)
    return np.diag(epsilon)

N4 = 50
v4 = 0.5
w4 = 1.0
W_values = [0.2, 0.4]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for col, W in enumerate(W_values):
    np.random.seed(42)
    H_total = ssh_hamiltonian_obc(N4, v4, w4) + disorder_matrix(N4, W)
    E_dis, V_dis = np.linalg.eigh(H_total)

    axes[0, col].plot(range(len(E_dis)), np.sort(E_dis), 'go', markersize=3)
    axes[0, col].set_xlabel('Eigenvalue index')
    axes[0, col].set_ylabel('Energy')
    axes[0, col].set_title(f'Spectrum: W={W}')
    axes[0, col].axhline(0, color='gray', linestyle='--', alpha=0.5)
    axes[0, col].grid(True, alpha=0.3)

    idx_near_zero = np.argsort(np.abs(E_dis))[:2]
    sites = np.arange(2 * N4)

    for idx in idx_near_zero:
        prob = np.abs(V_dis[:, idx])**2
        axes[1, col].bar(sites, prob, alpha=0.6, label=f'E={E_dis[idx]:.4e}')

    axes[1, col].set_xlabel('Site index')
    axes[1, col].set_ylabel(r'$|\psi|^2$')
    axes[1, col].set_title(f'Near-zero states: W={W}')
    axes[1, col].legend()
    axes[1, col].grid(True, alpha=0.3)

plt.suptitle(f'Robustness of Edge States (v={v4}, w={w4}, |w-v|={abs(w4-v4)})', fontsize=14)
plt.tight_layout()
plt.savefig('task4_robustness.png', dpi=150)
plt.show()
