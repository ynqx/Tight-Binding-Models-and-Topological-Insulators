import numpy as np
from scipy.linalg import ishermitian
import matplotlib.pyplot as plt


def hamiltonian_pbc(N, t=1.0):
    """Task 1a: Tight-binding Hamiltonian with periodic boundary conditions."""
    H = np.zeros((N, N), dtype=complex)
    for n in range(N):
        H[n, (n + 1) % N] = -t
        H[(n + 1) % N, n] = -t
    return H


def hamiltonian_obc(N, t=1.0):
    """Task 1b: Tight-binding Hamiltonian with open boundary conditions."""
    H = np.zeros((N, N), dtype=complex)
    for n in range(N - 1):
        H[n, n + 1] = -t
        H[n + 1, n] = -t
    return H


N = 10
H_pbc = hamiltonian_pbc(N)
H_obc = hamiltonian_obc(N)

print(f"PBC Hamiltonian (N={N}):")
print(np.real(H_pbc))
print(f"Hermitian: {ishermitian(H_pbc)}\n")

print(f"OBC Hamiltonian (N={N}):")
print(np.real(H_obc))
print(f"Hermitian: {ishermitian(H_obc)}")


N = 100

E_pbc, V_pbc = np.linalg.eigh(hamiltonian_pbc(N))
E_obc, V_obc = np.linalg.eigh(hamiltonian_obc(N))

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(N), E_pbc, 'bo', markersize=4, label='PBC')
ax.plot(range(N), E_obc, 'r+', markersize=6, label='OBC')
ax.set_xlabel('Eigenvalue index')
ax.set_ylabel('Energy')
ax.set_title(f'Energy Spectrum (N={N})')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task2b_energy_spectrum.png', dpi=150)
plt.show()


fig, ax = plt.subplots(figsize=(10, 5))
sites = np.arange(N)
labels = ['Ground state', '1st excited', '2nd excited']
for i in range(3):
    prob = np.abs(V_pbc[:, i])**2
    ax.plot(sites, prob, 'o-', markersize=3, label=f'{labels[i]} (E={E_pbc[i]:.4f})')
ax.set_xlabel('Site n')
ax.set_ylabel(r'$|\psi_m(x)|^2$')
ax.set_title(f'PBC Wavefunction Probability (N={N})')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task2c_pbc_wavefunctions.png', dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(10, 5))
for i in range(3):
    prob = np.abs(V_obc[:, i])**2
    ax.plot(sites, prob, 'o-', markersize=3, label=f'{labels[i]} (E={E_obc[i]:.4f})')
ax.set_xlabel('Site n')
ax.set_ylabel(r'$|\psi_m(x)|^2$')
ax.set_title(f'OBC Wavefunction Probability (N={N})')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task2d_obc_wavefunctions.png', dpi=150)
plt.show()





