# Tight-Binding Models and Topological Insulators

Numerical simulations of 1D tight-binding models and the Su–Schrieffer–Heeger (SSH) topological insulator, implemented in Python using NumPy/SciPy.

## Overview

This project explores two models in condensed matter physics:

1. **Simple 1D Tight-Binding Model** — constructs and diagonalizes the nearest-neighbor hopping Hamiltonian under both periodic (PBC) and open (OBC) boundary conditions, comparing energy spectra and wavefunction probability densities.

2. **Su–Schrieffer–Heeger (SSH) Model** — a paradigmatic 1D topological insulator with a two-site unit cell and alternating hopping amplitudes $v$ and $w$. The project reproduces the topological phase transition at $v = w$, identifies in-gap zero-energy edge states in the topological phase ($w > v$), and verifies their robustness against on-site disorder.

## Files

| File | Description |
|---|---|
| `Simple-1D-Tight-Binding-Model.py` | PBC/OBC Hamiltonians, energy spectrum, and wavefunction plots for a uniform 1D chain |
| `Su–Schrieffer–Heeger.py` | SSH Hamiltonian (PBC & OBC), band structure, edge state detection, disorder robustness |

## Generated Plots

- `Simple-1D-Tight-Binding-Model_energy_spectrum.png` — PBC vs OBC energy eigenvalues
- `Simple-1D-Tight-Binding-Model_pbc_wavefunctions.png` — lowest three PBC eigenstates
- `Simple-1D-Tight-Binding-Model_obc_wavefunctions.png` — lowest three OBC eigenstates
- `task2a_ssh_band_structure.png` — SSH band structure for $v/w \in \{0.5, 1, 2\}$ (PBC)
- `task3a_obc_spectrum.png` — SSH energy spectrum (OBC) showing in-gap states for $v < w$
- `task3c_edge_wavefunctions.png` — zero-energy edge state wavefunctions localized at chain ends
- `task4_robustness.png` — edge state persistence under uniform on-site disorder

## Physics Summary

The SSH Hamiltonian for $N$ unit cells is:

$$H = \sum_{n=1}^{N} \left[ v \, |n, B\rangle\langle n, A| + w \, |n+1, A\rangle\langle n, B| + \text{h.c.} \right]$$

- **Trivial phase** ($v > w$): no in-gap states
- **Topological phase** ($v < w$): two zero-energy edge states protected by chiral symmetry, exponentially localized at the chain boundaries
- **Topological robustness**: edge states survive on-site disorder $\epsilon_i \sim \mathcal{U}[-W, W]$ so long as $W \ll |w - v|$



Each script saves all plots to the working directory.
