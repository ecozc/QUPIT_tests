from qutip import basis, sigmaz, sigmax, sigmam, sesolve, mesolve, steadystate, expect
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

#Problem 1) a)
# 2-level system: dimension = 2
g = basis(2, 0)   # excited state |0⟩
e = basis(2, 1)   # ground state |1⟩

# quick sanity check (overlaps)
print("⟨g|e⟩ =", g.dag() * e)   # should be 0j
print("⟨g|g⟩ =", g.dag() * g)   # should be (1+0j)


#Problem 1) b)
def H_rwa(delta, Omega):
    # projector onto excited state |1><1|
    proj_e = basis(2, 1) * basis(2, 1).dag()
    
    # sigma_x in the {|0>,|1>} basis
    sx     = sigmax()
    
    return -delta * proj_e + (Omega/2) * sx
H = H_rwa(delta=0.5, Omega=1.0)
print("b)", H)

#Problem 1) c)
def H_rwa(delta, Omega):
    # projector onto excited state |1><1|
    proj_e = basis(2, 1) * basis(2, 1).dag()
    # sigma_x in the computational basis
    return -delta * proj_e + (Omega / 2) * sigmax()

# Simulation parameters
delta  = 0.0               # detuning
Omegas = [0.5, 1.0, 2.0]   # Rabi frequencies
times  = np.linspace(0, 10, 400)
psi0   = basis(2, 0)       # start in the ground state |0>

# Run the simulation and plot $<\sigma_z>(t)$ for each $\Omega$
plt.figure(figsize=(8, 5))
for Omega in Omegas:
    H      = H_rwa(delta, Omega)
    result = sesolve(H, psi0, times, e_ops=[sigmaz()])
    plt.plot(times, result.expect[0], label=f'$\Omega$ = {Omega}')

plt.xlabel('Time')
plt.ylabel('$<\sigma_z>$')
plt.title('Rabi Oscillations at $\Delta$ = 0')
plt.legend()
plt.tight_layout()
plt.show()

#Problem 2) a)
def H_rwa(delta, Omega=1.0):
    """
    RWA Hamiltonian H = -delta*|1><1| + (Omega/2)*sigma_x
    """
    proj_e = basis(2, 1) * basis(2, 1).dag()
    return -delta * proj_e + (Omega/2) * sigmax()

# Parameters
Omega  = 1.0
deltas = [0, -Omega, Omega, 3*Omega]
times  = np.linspace(0, 10, 400)
psi0   = basis(2, 0)     # start in |g>

plt.figure(figsize=(7,5))
for delta in deltas:
    H      = H_rwa(delta, Omega)
    result = sesolve(H, psi0, times, e_ops=[sigmaz()])
    sz_t   = result.expect[0]
    P_e    = 0.5*(1 - sz_t)
    label  = f"$\Delta$={delta/Omega:.0f} Ω"
    plt.plot(times, P_e, label=label)

plt.xlabel("Time")
plt.ylabel("Excited‐state population $P_e(t)$")
plt.title("Off‐resonant Rabi Oscillations ($\Omega$=1)")
plt.legend()
plt.tight_layout()
plt.show()


#Problem 2) b)

Omega = 1.0


deltas = np.array([0, 1, 2, 4, 8]) * Omega


delta_cont = np.linspace(0, 8*Omega, 500)
Omega_R_cont = np.sqrt(Omega**2 + delta_cont**2)
Amp_cont     = Omega**2 / (Omega**2 + delta_cont**2)

# The discrete values at our chosen detunings
Omega_R = np.sqrt(Omega**2 + deltas**2)
Amp     = Omega**2 / (Omega**2 + deltas**2)

# effective Rabi frequency vs detuning
plt.figure()
plt.plot(delta_cont/Omega, Omega_R_cont/Omega, label='Analytical')
plt.scatter(deltas/Omega, Omega_R/Omega,     label='$\Delta$ = {0,1,2,4,8}$\Omega$')
plt.xlabel('Detuning $\Delta$ / $\Omega$')
plt.ylabel('Effective Rabi freq. $\Omega_R$ / $\Omega$')
plt.title('$\Omega_R$ vs $\Delta$')
plt.legend()
plt.tight_layout()

#  amplitude vs detuning 
plt.figure()
plt.plot(delta_cont/Omega, Amp_cont, label='Analytical')
plt.scatter(deltas/Omega, Amp,      label='$\Delta$ = {0,1,2,4,8}Ω')
plt.xlabel('Detuning $\Delta$ / $\Omega$')
plt.ylabel('Max excitation amplitude')
plt.title('Oscillation amplitude vs $\Delta$')
plt.legend()
plt.tight_layout()

plt.show()

# Problem 3) a)


def problem_3a():

    Omega   = 1.0                      
    Gammas  = [0.0,0.5,1.0, 3.0, 5.0]          
    t_max   = 20                      
    n_steps = 1000
    times   = np.linspace(0, t_max, n_steps)
    psi0    = basis(2, 1)              
    plt.figure(figsize=(8,5))

    for Gamma in Gammas:
        H    = (Omega/2) * sigmax()
        c_op = np.sqrt(Gamma/2) * sigmam()

        # Solve master equation
        result = mesolve(H, psi0, times,
                         c_ops=[c_op],
                         e_ops=[sigmaz()])

        sz_t = result.expect[0]                   
        P_e  = 0.5 * (1 + sz_t)                  

        # analytic steady-state on resonance
        P_ss = Omega**2 / (2*Omega**2 + Gamma**2)

        # raw Rabi oscillation
        plt.plot(times, P_e,
                 label=rf'$\Gamma={Gamma:.0f}\,\Omega$')

        # overlay the steady-state line
        plt.hlines(P_ss, 0, t_max,
                   colors='gray', linestyles='--',
                   label=None)

    plt.xlabel('Time')
    plt.ylabel(r'$P_e(t)$')
    plt.title('Problem 3a: Damped Rabi Oscillations (resonant, Δ=0)')
    plt.xlim(0, t_max)
    plt.ylim(0, 1.02)
    # Add one legend entry for the gray lines:
    plt.plot([], [], '--', color='gray', label=r'$P_{ss}=\frac{\Omega^2}{2\Omega^2+\Gamma^2}$')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    problem_3a()


# Problem 3) b)
# For the weak damping (as Gamma ->0) we see in the plot that the behaviour 
# approaches to effective Rabi frequency from problem 2. Basically,  
# the damped‐oscillation frequency reduces to the undamped Rabi frequency.





# Problem 3) c)

def H_rwa(delta):
    proj_e = basis(2,1) * basis(2,1).dag()
    return -delta * proj_e + 0.5 * sigmax()

Omega   = 1.0
deltas  = np.linspace(-5, 5, 201)  
Gammas  = [0.5, 1.0, 2.0]            



plt.figure(figsize=(8,5))

for Gamma in Gammas:
    P_ss = []
    for Delta in deltas:
        H     = H_rwa(Delta)
        c_op  = np.sqrt(Gamma/2) * sigmam()

        rho_ss = steadystate(H, [c_op])

       # excited‐state projector
        proj_e = basis(2,0) * basis(2,0).dag()
        # The real challenging factor here was that it took me an entire day just to realise that in qutip, |0> was the excited state and |1> was the ground state.
       
        P_e = expect(proj_e, rho_ss)
        P_ss.append(P_e)


    plt.plot(deltas/Omega, P_ss, label=f'Γ/Ω = {Gamma:.1f}')


Gamma_ana = 1.0
P_ana = Omega**2 / (2*Omega**2 + 4*deltas**2 + Gamma_ana**2)
print("Δ =", deltas[  0], "sim P =", P_ss[  0], "ana P =", P_ana[  0])
print("Δ =", deltas[-1], "sim P =", P_ss[-1], "ana P =", P_ana[-1])
Gamma = 1.0

# Hamiltonian at zero detuning
H0    = H_rwa(0)

# collapse operator for total rate Γ
c_op  = np.sqrt(Gamma) * sigmam()

rho_ss0 = steadystate(H0, [c_op])

# test codes to check delta values
P_e0 = expect(basis(2,0)*basis(2,0).dag(), rho_ss0)
print("numeric P_e @ Δ=0:", P_e0)
print("analytic P_e @ Δ=0:", Omega**2/(2*Omega**2 + Gamma**2))

plt.plot(deltas/Omega, P_ana, 'k--', lw=1.5,
         label='Analytic (Γ/Ω=1)')

plt.xlabel('Detuning Δ / Ω')
plt.ylabel('Steady‐state $P_e$')
plt.title('Maximally Achievable Excited‐State Population')
plt.legend()
plt.tight_layout()
plt.show()