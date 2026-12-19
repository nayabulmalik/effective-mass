
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==========================================
# 1. Load SIESTA band structure
# ==========================================

data = np.loadtxt("band.dat", comments="#")

k_all = data[:, 0]
E_all = data[:, 1]

# SIESTA GNUBANDS output:
# Each band contains Nk consecutive k-points.
# Read Nk from the header.
with open("band.dat", "r") as f:
    for line in f:
        if "Nbands, Nspin, Nk" in line:
            Nbands = int(line.split("=")[1].split()[0])
            Nspin = int(line.split("=")[1].split()[1])
            Nk = int(line.split("=")[1].split()[2])
            break

# Use one spin channel (non-spin-polarized)
# Reconstruct individual bands
energies = E_all[:Nbands * Nk].reshape(Nbands, Nk).T
k = k_all[:Nk]

print("Number of bands:", Nbands)
print("Number of k-points:", Nk)

# ==========================================
# 2. Set Fermi energy
# ==========================================

Ef = 0.0

E = energies - Ef

# ==========================================
# 3. Find VBM and CBM
# ==========================================

VBM = np.max(E[E <= 0])
CBM = np.min(E[E > 0])

vbm_idx, vbm_band = np.where(E == VBM)
cbm_idx, cbm_band = np.where(E == CBM)

vbm_idx = vbm_idx[0]
vbm_band = vbm_band[0]

cbm_idx = cbm_idx[0]
cbm_band = cbm_band[0]

print("\nVBM energy:", VBM, "eV")
print("CBM energy:", CBM, "eV")
print("Band gap:", CBM - VBM, "eV")

print("VBM k-point:", k[vbm_idx])
print("CBM k-point:", k[cbm_idx])

# ==========================================
# 4. Extract points around extrema
# ==========================================

N = 10

def extract_region(idx, band):

    start = max(0, idx - N)
    end = min(len(k), idx + N + 1)

    return k[start:end], E[start:end, band]

kv, Ev = extract_region(vbm_idx, vbm_band)
kc, Ec = extract_region(cbm_idx, cbm_band)

# ==========================================
# 5. Quadratic fitting
# ==========================================

def quad(k, a, b, c):
    return a*k**2 + b*k + c

popt_v, _ = curve_fit(quad, kv, Ev)
popt_c, _ = curve_fit(quad, kc, Ec)

a_v, b_v, c_v = popt_v
a_c, b_c, c_c = popt_c

# ==========================================
# 6. Effective mass calculation
# ==========================================

# Assumption:
# k in Angstrom^-1
# Energy in eV

hbar2_2me = 3.809982

m_hole = hbar2_2me / abs(a_v)
m_electron = hbar2_2me / abs(a_c)

print("\n===== Quadratic Fit Results =====")

print("VBM: E(k) = ak^2 + bk + c")
print("a =", a_v)
print("b =", b_v)
print("c =", c_v)

print("\nCBM: E(k) = ak^2 + bk + c")
print("a =", a_c)
print("b =", b_c)
print("c =", c_c)

print("\n===== Effective Mass =====")

print("Electron effective mass =", m_electron, "m_e")
print("Hole effective mass =", m_hole, "m_e")

# ==========================================
# 7. Plot VBM fitting
# ==========================================

plt.figure(figsize=(7, 5))

plt.scatter(kv, Ev, label="VBM data")

kfit_v = np.linspace(kv.min(), kv.max(), 200)

plt.plot(kfit_v, quad(kfit_v, *popt_v),
         label="Quadratic fit")

plt.xlabel("k (Å$^{-1}$)")
plt.ylabel("Energy (eV)")
plt.title("VBM Effective Mass Fitting")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("VBM_effective_mass.png", dpi=300)
plt.show()

# ==========================================
# 8. Plot CBM fitting
# ==========================================

plt.figure(figsize=(7, 5))

plt.scatter(kc, Ec, label="CBM data")

kfit_c = np.linspace(kc.min(), kc.max(), 200)

plt.plot(kfit_c, quad(kfit_c, *popt_c),
         label="Quadratic fit")

plt.xlabel("k (Å$^{-1}$)")
plt.ylabel("Energy (eV)")
plt.title("CBM Effective Mass Fitting")


# ==========================================
# 7. Convert effective mass into kg
# ==========================================

me = 9.1093837e-31  # Free electron mass in kg

electron_kg = m_electron * me
hole_kg = m_hole * me

print("\n===== Effective Mass in SI Units =====")

print(f"Electron effective mass = {electron_kg:.6e} kg")
print(f"Hole effective mass = {hole_kg:.6e} kg")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("CBM_effective_mass.png", dpi=300)
plt.show()

