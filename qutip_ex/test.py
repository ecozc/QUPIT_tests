#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt

from qutip import basis, sesolve, sigmax

# 1a) basis states
g = basis(2,0)    # ground
e = basis(2,1)    # excited

# 1b) resonant RWA Hamiltonian H(Δ,Ω)
#    H = −ℏΔ |e><e| + (ℏΩ/2) σ_x
def H_rwa(delta, Omega):
    return -delta * (e * e.dag()) + (Omega/2) * sigmax()

# 1c) simulate three resonant Rabi drives (Δ=0), Ω = 0.5, 1.0, 2.0
times = np.linspace(0, 10, 500)
plt.figure(figsize=(6,4))

for Omega in (0.5, 1.0, 2.0):
    H = H_rwa(0.0, Omega)
    # solve Schrödinger eqn; measure population of |e>
    result = sesolve(H, g, times, [e * e.dag()])
    P_e = result.expect[0].real

    plt.plot(times, P_e, label=rf'$\Omega={Omega}$')

plt.xlabel('Time')
plt.ylabel(r'$P_e = \langle e|\,\rho\,|e\rangle$')
plt.title('Resonant Rabi Oscillations (Problem 1c)')
plt.legend()
plt.tight_layout()
plt.show()
