from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp
import time

c0 = 8         # initial concentration [g/kg]
T = 15        # temperature [°C]

L_mean = 100.0        # seed average length [μm]
sigma_L = 10.0        # seed length std dev [μm]
m_seed = 1.0          # seed mass [g]

rho_c = 1.11e-12      # crystal density [g/μm^3]
kv = np.pi / 4        # shape factor [-] (cylinder)

L_max = 500.0         # max length [μm]
dL = 1              # bin length [μm]
t_max = 3600/2         # simulation time [s]


# Solubility: c* = a * exp(b*T)
a = 3.37                # [g/kg]
b = 0.0359              # [1/°C]


# gets looks for the file in the folder and renames the headings
here = Path(__file__).parent
df = pd.read_csv(here / "SoF-Coursework-26-27-KineticData.csv")
df.columns = ["S", "G", "Nuc_rate"]


#Fitting function of G to S
S = df["S"].to_numpy()   # supersaturation [-]
G = df["G"].to_numpy()   # growth rate [µm/s]

#print (S)
#print (G)

#Defining piece wize groth function
def growth_function(S, k1, k2, k3, S_switch):
    """Piecewise growth rate function
       S < 1            : G = 0 (undersaturated warning)
       1 <= S < S_switch: G = k1 (S-1)^k2
       S >= S_switch    : G = k3*S + k4 
    """
    S = np.asarray(S, dtype=float)

    if np.any(S<1):
        warnings.warn("S<1, understaturation, G=0")

    S_part_1 = k1 * (S-1) ** k2
    k4 = (k1 * (S_switch - 1) ** k2) - k3*S_switch
    S_part_2 = k3 * S + k4

    return np.where(S<1, 0, np.where(S<S_switch, S_part_1, S_part_2))



#fitting Piece wize growth function parameters
fit_var_G, covar_G = curve_fit(
    growth_function, S, G,
    p0=[50, 2.5, 35, 1.4],                       # k1, k2, k3, S_switch
    bounds=([0, 0, 0, 1.05], [np.inf, 10, np.inf, 3.0]),
    max_nfev=20000,)

k1, k2, k3, S_switch = fit_var_G
k4 = k1 * (S_switch - 1)**k2 - k3 * S_switch
print(f"k1 = {k1:.2f}, k2 = {k2:.2f}, k3 = {k3:.2f}, k4 = {k4:.2f}, S_switch = {S_switch:.3f}")
print(f"for 1 < S < {S_switch:.3f} use: {k1:.2f}*(S-1)^{k2:.2f}, for S > {S_switch:.3f} use: {k3:.2f}*S + {k4:.2f}")


#R^2 for Growth function
G_pred = growth_function(S, *fit_var_G)          # predicted G at each S
SS_res = np.sum((G - G_pred)**2)                 # unexplained error
SS_tot = np.sum((G - np.mean(G))**2)             # total variation in data
R2 = 1 - SS_res / SS_tot
print(f"R² = {R2:.5f}")

x = []   # 1 / ln(S)^2
y = []   # ln(B)

for i in range(len(df)):
    if df["Nuc_rate"][i]>0 and df["S"][i]>1:
        x.append(1/(np.log(df["S"][i])**2))
        y.append(np.log(df["Nuc_rate"][i]))

x=np.array(x)
y=np.array(y)
slope,intercept=np.polyfit(x,y,1)
r=np.corrcoef(x,y)[0,1]
A=np.exp(intercept)
B=-slope
print(f"A = {A:.4e}")
print(f"B = {B:.4f}")

L = np.arange(dL / 2, L_max, dL)

# full normal pdf 
f = np.exp(-(L - L_mean) ** 2 / (2 * sigma_L ** 2)) / (sigma_L * np.sqrt(2 * np.pi))

m3=(rho_c * kv * np.sum(f * L ** 3 * dL))
# total number of seeds from the mass constraint
N_seed = m_seed /m3
n0 = N_seed * f          # crystals per μm

print(f"N_seed = {N_seed:.3e}")
print(f"mass   = {rho_c * kv * np.sum(n0 * L**3 * dL):.6f} g")
plt.figure(figsize=(6, 4))
plt.plot(L, n0)
plt.xlabel("Crystal length, L [μm]")
plt.ylabel("n(L,0) [crystals/μm]")
plt.title("Seed distribution")
plt.xlim(40, 160)
plt.savefig(here/ "seeds.png", dpi=200)
print("saved seeds.png")

# Solubility and supersaturation
def solubility(T):
    return a * np.exp(b * T)

def supersaturation(c, T):
    return c / solubility(T)

c_star = solubility(T)              # solubility at 15 °C [g/kg]
S0 = supersaturation(c0, T)         # initial supersaturation [-]

print(f"c*  = {c_star:.3f} g/kg")
print(f"S0  = {S0:.3f}")
print(f"max solute that can crystallise = {c0 - c_star:.3f} g/kg")

# ---------- Setup ----------
m_solvent = 1.0                 # solvent mass [kg]  (assumed basis, not in Table 1)
c_star = solubility(T)          # c* at 15 °C [g/kg]
N_bin = len(L)                  # number of size bins (500)


# ---------- Kinetics: links the two phases ----------
def kinetics(c):
    """Growth rate G [μm/s] and nucleation rate J [crystals/s] from concentration."""
    S = c / c_star
    if S > 1:
        G = float(growth_function(S, *fit_var_G))
        J = A * np.exp(-B / np.log(S)**2) * m_solvent
    else:
        G = 0.0
        J = 0.0
    return G, J


# ---------- Solid phase: population balance ----------
def solid_phase(f, G, J):
    """df/dt for every size bin."""
    dfdt = np.zeros(N_bin)
    for i in range(N_bin):
        if i == 0:
            flux_in = J                 # boundary condition at L = 0
        else:
            flux_in = G * f[i-1]        # growth in from the bin below
        flux_out = G * f[i]             # growth out to the bin above
        dfdt[i] = (flux_in - flux_out) / dL
    return dfdt


# ---------- Liquid phase: solute mass balance ----------
def liquid_phase(dfdt):
    """dc/dt: solute leaves the liquid at the rate the crystals gain mass."""
    mass_rate = 0.0                     # [g/s]
    for i in range(N_bin):
        mass_rate = mass_rate + rho_c * kv * L[i]**3 * dfdt[i] * dL
    dcdt = -mass_rate / m_solvent
    return dcdt


# ---------- Combine both phases for the solver ----------
def rhs(t, y):
    f = y[:N_bin]                       # solid phase state
    c = y[N_bin]                        # liquid phase state

    G, J = kinetics(c)
    dfdt = solid_phase(f, G, J)
    dcdt = liquid_phase(dfdt)

    dydt = np.zeros(N_bin + 1)
    for i in range(N_bin):
        dydt[i] = dfdt[i]
    dydt[N_bin] = dcdt
    return dydt


# ---------- Initial conditions ----------
y0 = np.zeros(N_bin + 1)
for i in range(N_bin):
    y0[i] = n0[i]                       # seeds
y0[N_bin] = c0                          # initial concentration


# ---------- Solve ----------
t_out = np.concatenate(([0.0], np.logspace(-1, np.log10(t_max), 499)))
sol = solve_ivp(rhs, [0, t_max], y0, method="LSODA",
                t_eval=t_out, rtol=1e-6, atol=1e-8)
print("solver finished:", sol.success)

f_end = sol.y[:N_bin, -1]               # final size distribution
c_t = sol.y[N_bin]                      # concentration over time

print(sol.y[:N_bin, -1])                                   # all 500 final PSD values [crystals/μm]
print(f"final concentration = {sol.y[N_bin, -1]:.4f} g/kg")

# ---------- Checks ----------
m_end = rho_c * kv * np.sum(f_end * L**3 * dL)
c_check = c0 - (m_end - m_seed) / m_solvent
print(f"final c = {c_t[-1]:.4f} g/kg, from crystal mass = {c_check:.4f} g/kg")
print(f"final S = {c_t[-1] / c_star:.4f}, crystal mass = {m_end:.4f} g")
print(f"f in the last bin at the end = {f_end[-1]:.3e}")

# ---------- Plot the size distribution at the final time ----------
f_end = sol.y[:N_bin, -1]               # all bins, last time point

plt.figure(figsize=(7, 5))
plt.plot(L, f_end, label=f"t = {t_out[-1]:.0f} s")
plt.xlabel("Crystal length, L [μm]")
plt.ylabel("f(t, L) [crystals/μm]")
plt.xlim(0, 250)
plt.legend()
plt.tight_layout()
plt.savefig(here / "psd_final.png", dpi=200)
print("saved psd_final.png")

for i in range(N_bin):
    print(f"L = {L[i]:6.1f} μm    f = {sol.y[i, -1]:.4e} crystals/μm")
print(f"final concentration = {sol.y[N_bin, -1]:.4f} g/kg")

# ---------- Method of moments ----------
def moments_rhs(t, z):
    """z = [m0, m1, m2, m3, c]. Returns dz/dt."""
    c = z[4]
    G, J = kinetics(c)

    dzdt = np.zeros(5)
    dzdt[0] = J                                   # dm0/dt = J
    for j in range(1, 4):
        dzdt[j] = j * G * z[j-1]                  # dmj/dt = j G m(j-1)
    dzdt[4] = -rho_c * kv * dzdt[3] / m_solvent   # dc/dt = -rho_c kv dm3/dt
    return dzdt

# initial moments from the seed distribution, then c0
z0 = np.zeros(5)
for j in range(4):
    for i in range(N_bin):
        z0[j] = z0[j] + L[i]**j * n0[i] * dL
z0[4] = c0

sol_mom = solve_ivp(moments_rhs, [0, t_max], z0, method="LSODA",
                    t_eval=t_out, rtol=1e-8, atol=1e-10)
print("moments solver finished:", sol_mom.success)

# moments of the PBE solution at every output time
pbe_mom = np.zeros((4, len(t_out)))
for k in range(len(t_out)):
    for j in range(4):
        for i in range(N_bin):
            pbe_mom[j, k] = pbe_mom[j, k] + L[i]**j * sol.y[i, k] * dL

# compare the two methods at the final time
print("final time comparison (PBE vs method of moments)")
for j in range(4):
    diff = 100 * (pbe_mom[j, -1] - sol_mom.y[j, -1]) / sol_mom.y[j, -1]
    print(f"m{j}: PBE = {pbe_mom[j, -1]:.4e}   MoM = {sol_mom.y[j, -1]:.4e}   difference = {diff:.2f} %")
print(f"c : PBE = {c_t[-1]:.4f}   MoM = {sol_mom.y[4, -1]:.4f} g/kg")
print(f"mean size m1/m0: PBE = {pbe_mom[1, -1] / pbe_mom[0, -1]:.1f}   MoM = {sol_mom.y[1, -1] / sol_mom.y[0, -1]:.1f} μm")

# plot both methods against time
plt.figure(figsize=(7, 5))
plt.subplot(1, 2, 1)
plt.plot(t_out, c_t, label="PBE")
plt.plot(t_out, sol_mom.y[4], "--", label="Method of moments")
plt.xscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Concentration [g/kg]")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(t_out, pbe_mom[1] / pbe_mom[0], label="PBE")
plt.plot(t_out, sol_mom.y[1] / sol_mom.y[0], "--", label="Method of moments")
plt.xscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Mean crystal length [μm]")
plt.legend()

plt.tight_layout()
plt.savefig(here / "moments_check.png", dpi=200)
print("saved moments_check.png")
# ================= Bin-length study: PBE vs method of moments =================
def run_pbe(dL_i):
    """Solve the PBE with bin length dL_i. Returns grid, moments, c and final f."""
    L_i = np.arange(dL_i / 2, L_max, dL_i)
    N = len(L_i)

    pdf_i = np.exp(-(L_i - L_mean)**2 / (2 * sigma_L**2)) / (sigma_L * np.sqrt(2 * np.pi))
    n0_i = pdf_i * m_seed / (rho_c * kv * np.sum(pdf_i * L_i**3 * dL_i))   # seeds scaled to 1 g

    def rhs_i(t, y):
        f = y[:N]
        c = y[N]
        G, J = kinetics(c)

        dfdt = np.zeros(N)
        dfdt[0] = (J - G * f[0]) / dL_i                   # nucleation enters bin 1
        dfdt[1:] = G * (f[:-1] - f[1:]) / dL_i            # growth between bins
        dcdt = -rho_c * kv * np.sum(L_i**3 * dfdt) * dL_i / m_solvent
        return np.append(dfdt, dcdt)

    y0_i = np.append(n0_i, c0)
    sol_i = solve_ivp(rhs_i, [0, t_max], y0_i, method="LSODA",
                      t_eval=t_out, rtol=1e-6, atol=1e-8)

    mom_i = np.zeros((4, len(t_out)))
    for j in range(4):
        mom_i[j] = (L_i**j) @ sol_i.y[:N] * dL_i          # sum over bins at every time
    return L_i, mom_i, sol_i.y[N], sol_i.y[:N, -1]


bin_lengths = [0.1, 1.0, 10.0,50.0]                # [μm], edit this list to change the study
results = {}
for dL_i in bin_lengths:
    start = time.time()
    results[dL_i] = run_pbe(dL_i)
    print(f"dL = {dL_i:5.2f} μm   bins = {len(results[dL_i][0]):5d}   time = {time.time() - start:.1f} s")

# error of each bin length against the method of moments at the final time
print("\nbin length [μm]   error in m1 [%]   error in m2 [%]   error in c [%]")
err_m1 = []
for dL_i in bin_lengths:
    mom_i = results[dL_i][1]
    c_i = results[dL_i][2]
    e1 = 100 * (mom_i[1, -1] - sol_mom.y[1, -1]) / sol_mom.y[1, -1]
    e2 = 100 * (mom_i[2, -1] - sol_mom.y[2, -1]) / sol_mom.y[2, -1]
    ec = 100 * (c_i[-1] - sol_mom.y[4, -1]) / sol_mom.y[4, -1]
    err_m1.append(abs(e1))
    print(f"{dL_i:12.2f}      {e1:12.4f}      {e2:12.4f}      {ec:12.5f}")

# ================= One plot: liquid and solid phases, PBE and MoM =================
from matplotlib.lines import Line2D

fig_size = (9, 6.5)          # brief maximum is (7, 5): change to (7, 5) for the submitted figure

fig, ax1 = plt.subplots(figsize=fig_size)
ax2 = ax1.twinx()                                          # second y-axis for the solid phase

n_bins = len(bin_lengths)
liquid_cols = plt.cm.Blues(np.linspace(0.35, 0.95, n_bins))     # light = coarse bins, dark = fine bins
solid_cols = plt.cm.Reds(np.linspace(0.35, 0.95, n_bins))
widths = np.linspace(2.2, 0.8, n_bins)                          # coarse = thicker, fine = thinner
marker_colour = "#00e000"                                       # bright green dots
marker_idx = [80, 170, 260, 350, 440]                           # 5 output times that get a dot (MoM only)

for k_bin in range(n_bins):                                      # coarse first, so fine bins sit on top
    dL_i = bin_lengths[k_bin]
    mom_i = results[dL_i][1]
    mean_L = mom_i[1] / mom_i[0]
    ax1.plot(t_out, results[dL_i][2], "-", color=liquid_cols[k_bin], lw=widths[k_bin])
    ax2.plot(t_out, mean_L, "-", color=solid_cols[k_bin], lw=widths[k_bin])

mean_L_mom = sol_mom.y[1] / sol_mom.y[0]
ax1.plot(t_out, sol_mom.y[4], "k--", lw=1.0, zorder=5,
         marker="o", markersize=7, markerfacecolor=marker_colour, markeredgecolor="k", markeredgewidth=0.7,
         markevery=marker_idx)                                  # method of moments, liquid, with 5 dots
ax2.plot(t_out, mean_L_mom, "k--", lw=1.0)                      # method of moments, solid

ax1.axhline(c_star, color="grey", lw=0.8, ls=":")
ax1.set_xscale("log")
ax1.set_xlabel("Time [s]", fontsize=11)
ax1.set_ylabel("Concentration, c [g/kg]   (liquid phase)", fontsize=11, color=liquid_cols[-1])
ax2.set_ylabel("Mean crystal length, m1/m0 [μm]   (solid phase)", fontsize=11, color=solid_cols[-1])
ax1.tick_params(axis="y", colors=liquid_cols[-1], labelsize=10)
ax2.tick_params(axis="y", colors=solid_cols[-1], labelsize=10)
ax1.tick_params(axis="x", labelsize=10)

handles = []
for k_bin in range(n_bins):
    handles.append(Line2D([0], [0], color=liquid_cols[k_bin], lw=widths[k_bin],
                          label=f"Liquid, PBE bin = {bin_lengths[k_bin]} μm"))
for k_bin in range(n_bins):
    handles.append(Line2D([0], [0], color=solid_cols[k_bin], lw=widths[k_bin],
                          label=f"Solid, PBE bin = {bin_lengths[k_bin]} μm"))
handles.append(Line2D([0], [0], color="k", ls="--", lw=1.0, marker="o", markersize=7, markerfacecolor=marker_colour,
                      markeredgecolor="k", markeredgewidth=0.7, label="Method of moments"))
ax1.legend(handles=handles, fontsize=8, loc="center left", ncol=1)

plt.tight_layout()
plt.savefig(here / "mom_vs_pbe.png", dpi=200)
print("saved mom_vs_pbe.png")
# ================= Temperature study (method of moments) =================
# c* depends on T, so S = c / c*(T) changes with T. The kinetics G(S) and J(S) are the same fitted functions.
def run_mom_T(T_i, t_points):
    """Method of moments at temperature T_i. Returns z at the times in t_points."""
    c_star_i = a * np.exp(b * T_i)

    def kinetics_i(c):
        S_i = c / c_star_i
        if S_i > 1:
            G = float(growth_function(S_i, *fit_var_G))
            J = A * np.exp(-B / np.log(S_i)**2) * m_solvent
        else:
            G = 0.0
            J = 0.0
        return G, J

    def moments_rhs_i(t, z):
        G, J = kinetics_i(z[4])
        dzdt = np.zeros(5)
        dzdt[0] = J
        for j in range(1, 4):
            dzdt[j] = j * G * z[j-1]
        dzdt[4] = -rho_c * kv * dzdt[3] / m_solvent
        return dzdt

    sol_i = solve_ivp(moments_rhs_i, [0, max(t_points)], z0, method="LSODA",
                      t_eval=t_points, rtol=1e-8, atol=1e-10)
    return sol_i.y


T_values = np.arange(0.0, 25.0, 1.0)                       # [°C]
t_points = [10, 60, 600, 3600, 10800, 36000, 86400]        # [s]: 10 s, 1 min, 10 min, 1 h, 3 h, 10 h, 24 h
t_labels = ["10 s", "1 min", "10 min", "1 h", "3 h", "10 h", "24 h"]

L_T = np.zeros((len(t_points), len(T_values)))             # mean crystal length at each time and temperature
table = []
for k_T in range(len(T_values)):
    z_T = run_mom_T(T_values[k_T], t_points)
    for k_t in range(len(t_points)):
        L_T[k_t, k_T] = z_T[1, k_t] / z_T[0, k_t]          # mean length = m1 / m0
    mass_T = rho_c * kv * z_T[3, -1]                       # crystal mass at 24 h [g]
    table.append((T_values[k_T], c0 / (a * np.exp(b * T_values[k_T])), z_T[4, -1], mass_T,
                  z_T[1, -1] / z_T[0, -1], z_T[0, -1] / z0[0]))

# warn if the kinetics are being extrapolated beyond the supplied data
S0_max = c0 / (a * np.exp(b * T_values.min()))
if S0_max > S.max():
    print(f"WARNING: S0 reaches {S0_max:.2f} at {T_values.min():.0f} °C but the kinetic data only go up to S = {S.max():.2f}")

print("\nT [°C]   S0     c at 24 h [g/kg]   crystal mass [g]   mean length [μm]   crystals / seeds")
for row in table:
    print(f"{row[0]:5.0f}   {row[1]:5.2f}   {row[2]:12.3f}   {row[3]:16.3f}   {row[4]:14.1f}   {row[5]:12.2f}")

# ---------- plot: mean crystal length vs temperature, one curve per time ----------
fig, ax = plt.subplots(figsize=(9, 6.5))                   # brief maximum is (7, 5) for the submitted figure
cols = plt.cm.Reds(np.linspace(0.3, 0.95, len(t_points)))   # light = early, dark = late

for k_t in range(len(t_points)):
    ax.plot(T_values, L_T[k_t], "-", color=cols[k_t], lw=1.6, label=f"t = {t_labels[k_t]}")

ax.axhline(L_mean, color="grey", lw=0.8, ls=":", label="Seed mean length")
ax.set_xlabel("Temperature [°C]", fontsize=11)
ax.set_ylabel("Mean crystal length, m1/m0 [μm]", fontsize=11)
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(here / "temperature_study.png", dpi=200)
print("saved temperature_study.png")



# ================= PSD at different times (PBE) =================
t_show = [10, 60, 300, 600, 1800, 3600, 86400]             # [s]
t_lab  = ["10 s", "1 min", "5 min", "10 min", "30 min", "1 h", "24 h"]

fig, ax = plt.subplots(figsize=(9, 6.5))                   # brief maximum is (7, 5) for the submitted figure
cols = plt.cm.Blues(np.linspace(0.3, 0.95, len(t_show)))   # light = early, dark = late

ax.plot(L, n0, "k--", lw=1.0, label="Seed (t = 0)")
for k in range(len(t_show)):
    idx = np.argmin(np.abs(t_out - t_show[k]))             # nearest saved time point
    ax.plot(L, sol.y[:N_bin, idx], "-", color=cols[k], lw=1.6, label=f"t = {t_lab[k]}")

ax.set_xlabel("Crystal length, L [μm]", fontsize=11)
ax.set_ylabel("Number density, f(L,t) [# / μm]", fontsize=11)
ax.set_xlim(0, 300)                                        # change if your crystals grow past this
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(here / "psd_times.png", dpi=200)
print("saved psd_times.png")




# ================= Yield at selected time =================
t_sel = t_max                                    # [s]
c_sel = np.interp(t_sel, t_out, sol.y[N_bin])       # concentration at 30 min [g/kg]
yield_sel = (c0 - c_sel) / (c0 - c_star)
print(f"Yield at {t_sel} sec = {yield_sel*100:.2f} %  (c = {c_sel:.3f} g/kg)")




# ================= Time to reach selected % yield =================
c_t = sol.y[N_bin]                                  # solute concentration vs time [g/kg]
yield_t = (c0 - c_t) / (c0 - c_star)                # fraction of the crystallisable solute that has crystallised

target = 0.98
if yield_t.max() < target:
    print(f"Yield never reaches {target*100:.0f} % (max = {yield_t.max()*100:.2f} % at 24 h)")
else:
    k = np.argmax(yield_t >= target)                # first saved point at or above 99 %
    # linear interpolation between the point before and after for a more exact time
    t99 = np.interp(target, yield_t[k-1:k+1], t_out[k-1:k+1])
    print(f"Yield first reaches {target*100:.0f} % at t = {t99:.0f} s = {t99/60:.1f} min = {t99/3600:.2f} h")
# ================= ONE FIGURE: (a) MoM vs PBE, (b) PSD at different times =================
from matplotlib.lines import Line2D

fig, (axA, axB) = plt.subplots(1, 2, figsize=(7, 5))        # brief maximum is 7 x 5 in
axA2 = axA.twinx()                                          # second y-axis (solid phase) for panel (a)


# ================= ONE FIGURE: (a) MoM vs PBE, (b) PSD at different times =================
from matplotlib.lines import Line2D

fig, (axA, axB) = plt.subplots(1, 2, figsize=(7, 10/3))     # 1/3 shorter than the 7 x 5 in maximum
axA2 = axA.twinx()
n = len(bin_lengths)
blue, red = plt.cm.Blues(np.linspace(0.35, 0.95, n)), plt.cm.Reds(np.linspace(0.35, 0.95, n))
lw = np.linspace(1.8, 0.7, n)
dot = dict(marker="o", markersize=5, markerfacecolor="#00e000", markeredgecolor="k",
           markeredgewidth=0.6, markevery=[80, 170, 260, 350, 440])

# (a) PBE (ombre = bin length) vs method of moments
for k, dL_i in enumerate(bin_lengths):
    m = results[dL_i][1]
    axA.plot(t_out, results[dL_i][2], color=blue[k], lw=lw[k])
    axA2.plot(t_out, m[1] / m[0], color=red[k], lw=lw[k])
axA.plot(t_out, sol_mom.y[4], "k--", lw=0.9, zorder=5, **dot)
axA2.plot(t_out, sol_mom.y[1] / sol_mom.y[0], "k--", lw=0.9)
axA.axhline(c_star, color="grey", lw=0.7, ls=":")
axA.set(xscale="log", title="(a) PBE vs method of moments")
axA.set_xlabel("Time [s]", fontsize=8)
axA.set_ylabel("Concentration [g/kg]", fontsize=8, color=blue[-1])
axA2.set_ylabel("Mean length, m1/m0 [μm]", fontsize=8, color=red[-1])
axA.tick_params(axis="y", colors=blue[-1]); axA2.tick_params(axis="y", colors=red[-1])
b = f"{bin_lengths[0]:g}→{bin_lengths[-1]:g} μm bins"
axA.legend([Line2D([0], [0], color=blue[0], lw=1.5), Line2D([0], [0], color=red[0], lw=1.5),
            Line2D([0], [0], color="k", ls="--", lw=0.9, **{k: v for k, v in dot.items() if k != "markevery"})],
           [f"Liquid, PBE {b}", f"Solid, PBE {b}", "Method of moments"],
           fontsize=4.5, loc="center right", handlelength=1.6, borderpad=0.4, labelspacing=0.3)

# (b) size distribution at different times
t_show = [10, 60, 300, 600, 1800, 3600, 86400]
t_lab = ["10 s", "1 min", "5 min", "10 min", "30 min", "1 h", "24 h"]
cols = plt.cm.Blues(np.linspace(0.3, 0.95, len(t_show)))
axB.plot(L, n0, "k--", lw=0.9, label="Seed (t = 0)")
for k, ts in enumerate(t_show):
    axB.plot(L, sol.y[:N_bin, np.argmin(np.abs(t_out - ts))], color=cols[k], lw=1.2, label=f"t = {t_lab[k]}")
axB.set(xlim=(0, 300), title="(b) Size distribution vs time")
axB.set_xlabel("Crystal length, L [μm]", fontsize=8)
axB.set_ylabel("Number density, f(L,t) [# / μm]", fontsize=8)
axB.legend(fontsize=4.5, loc="upper right", handlelength=1.6, borderpad=0.4, labelspacing=0.3)
axB.grid(alpha=0.3)

for ax in (axA, axA2, axB):
    ax.tick_params(labelsize=7)
    ax.title.set_fontsize(8)
plt.tight_layout()
plt.savefig(here / "combined_figure.png", dpi=300)