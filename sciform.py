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


# ====================================================================
# ============ ADD-ON: scenario studies + FOUR-PANEL FIGURE ===========
# (self-contained: paste at the very end of sciform.py)
# ====================================================================
from matplotlib.lines import Line2D

a, b = 3.37, 0.0359               # restore solubility constants (b was overwritten by an earlier plotting block)
def solubility(T):                    # c* = a exp(bT) [g/kg]  (skip if you already define it)
    return a * np.exp(b * T)
k1, k2, k3, S_switch = fit_var_G
k4 = k1 * (S_switch - 1)**k2 - k3 * S_switch

# ================= SCENARIO SETTINGS (edit these) =================
t_compare = 1800.0      # time at which the scenario PSDs are compared [s]

# Temperature comparison (same initial concentration, different temperatures)
c_T_study = 8.0         # initial concentration used for both temperature cases [g/kg]
T_low = 5.0             # low temperature case [°C]  (higher S0: larger crystals, more nucleation)
T_high = 20.0           # high temperature case [°C] (lower S0: smaller crystals, no nucleation)

# Concentration comparison (same temperature, different initial concentrations)
T_c_study = 15.0        # temperature used for both concentration cases [°C]
c_low = 6               # low initial concentration case [g/kg]
c_high = 20.0           # high initial concentration case [g/kg]

# Controlled cooling case: hold S constant by cooling from T_start to T_end
# (the initial concentration is then fixed by c0 = cool_S * c*(cool_T_start))
cool_S = 1.85           # supersaturation to hold constant [-] (keep below the MSZ band, S = 1.98–2.46 for 1800 s)
cool_T_start = 34.0     # starting temperature [°C]
cool_T_end = 15.0       # final temperature [°C]; once reached, T stays here and S falls


# ================= METASTABLE ZONE (MSZ) =================
"""
Key assumptions:
- S stays at S0 for the whole batch (conservative: overestimates nucleation, since S falls)
- Nucleation constants A, B are independent of temperature
- Batch time = t_max, solvent basis = m_solvent
"""
t_batch = t_max                                    # batch time used for the MSZ [s]

def S_limit(N_crit, t=t_batch, M=m_solvent):
    """Metastable limit S [-] at which N_crit nuclei form over time t (S held constant)."""
    J_crit = N_crit / (M * t)                      # critical nucleation rate [#/(s·kg)]
    return np.exp(np.sqrt(B / np.log(A / J_crit)))

# thresholds as % of seed number (N_seed from the mass-scaled seed distribution)
seed_pct = np.array([0.01, 0.1, 1, 10, 100])       # [% of seeds]
N_crit = seed_pct / 100 * N_seed                   # [# nuclei per batch]
S_lim = S_limit(N_crit)                            # [-]

print("\n===== Metastable zone =====")
print(f"Batch time used = {t_batch:.0f} s,  N_seed = {N_seed:.3e}")
print(f"{'Threshold':16s} {'N_crit':>10s} {'J_crit [#/s/kg]':>16s} {'S_limit':>8s}")
for p, Nc, Sl in zip(seed_pct, N_crit, S_lim):
    print(f"{p:g}% of seeds".ljust(16) + f" {Nc:10.2e} {Nc/(m_solvent*t_batch):16.2e} {Sl:8.3f}")
print(f"Base case S0 = {S0:.3f} -> " + ("inside the MSZ" if S0 < S_lim.min() else "inside or above the MSZ band"))


def plot_msz(ax, trajectories=(), T_lo=0, T_hi=35, label_paths=True, headroom=1.6):
    """Solubility diagram with MSZ band. trajectories: list of (T_array, c_array, label, colour).
       label_paths=False leaves the paths out of the legend (e.g. when another panel already labels them).
       headroom: y-axis top as a multiple of the highest curve/start point, leaving room for the legend."""
    T_curve = np.linspace(T_lo, T_hi, 200)                       # [°C]
    c_curve = solubility(T_curve)                                # solubility [g/kg]

    ax.plot(T_curve, c_curve, "k-", lw=2, label="Solubility (S = 1)")
    ax.fill_between(T_curve, S_lim.min() * c_curve, S_lim.max() * c_curve, color="tab:orange", alpha=0.25,
                    label=f"Nucleation band: 0.01–100% of seed number nucleated in {t_batch:.0f} s (S = {S_lim.min():.2f}–{S_lim.max():.2f})")
    ax.plot(T_curve, S_lim[2] * c_curve, "--", color="tab:orange", label=f"1% of seed number nucleated (S = {S_lim[2]:.2f})")

    for T_traj, c_traj, lab, col in trajectories:                # operating paths
        T_traj = np.broadcast_to(T_traj, np.shape(c_traj))
        ax.plot(T_traj, c_traj, "-", color=col, lw=2, label=lab if label_paths else None)
        ax.plot(T_traj[0], c_traj[0], "o", color=col)            # start point
        ax.annotate("", xy=(T_traj[-1], c_traj[-1]), xytext=(T_traj[-2], c_traj[-2]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.5))

    ax.text(0.8 * T_hi, 0.6 * solubility(0.8 * T_hi), "Undersaturated", fontsize=8, ha="center")
    # concentration axis: up to the top of the MSZ band at T_hi, or the highest starting c if larger
    c_top = max([S_lim.max() * solubility(T_hi)] + [np.max(c_traj) for _, c_traj, _, _ in trajectories])
    ax.set(xlabel="Temperature [°C]", ylabel="Concentration [g/kg]", xlim=(T_lo, T_hi),
           ylim=(0, headroom * c_top))                                     # extra space at the top for the legend
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.95, borderaxespad=0.5,
              labelspacing=0.3, handlelength=1.6)

# =====================================================================
# ================= GENERAL SIMULATOR (for scenario studies) ==========
# =====================================================================
"""
simulate(c_init, T_func) runs the PBE for any initial concentration and temperature policy.

T_func(t, c) is a function that returns the vessel temperature [°C] at time t and concentration c.
Temperature is NOT an extra ODE: it is calculated from t and c every time the solver evaluates
the rates, then used to get c*(T), S, G and J.

Two ready-made temperature policies:
  T_constant(15)              -> T = 15 °C throughout (isothermal batch)
  T_constant_S(1.85, 5)       -> T = ln(c / (a·1.85)) / b, so c = 1.85·c*(T) and S stays at 1.85;
                                 T stops falling once it reaches 5 °C, after which S decays to 1

State vector: [f (N bins), c, L_shift]
  L_shift : total growth so far, dL_shift/dt = G; used to separate seed-grown crystals from nuclei
"""

def T_constant(T_value):
    """Isothermal policy: T = T_value [°C] at all times."""
    return lambda t, c: T_value

def T_constant_S(S_hold, T_end):
    """Constant-supersaturation policy: T such that c = S_hold * c*(T), but not below T_end [°C]."""
    return lambda t, c: max(np.log(c / (a * S_hold)) / b, T_end)


def growth_scalar(S_val):
    """Growth rate [μm/s] for one S value (same fitted piecewise law)."""
    if S_val <= 1:
        return 0.0
    return k1 * (S_val - 1)**k2 if S_val < S_switch else k3 * S_val + k4

def nucleation_scalar(S_val):
    """Nucleation rate [#/(s·kg)] for one S value."""
    if S_val <= 1:
        return 0.0
    return A * np.exp(-B / np.log(S_val)**2)


def simulate(c_init, T_func, t_end=t_max, dL_sim=dL, n_out=400):
    """Semi-discrete PBE + liquid mass balance with temperature policy T_func(t, c)."""
    L_s = np.arange(dL_sim / 2, L_max, dL_sim)
    N = len(L_s)
    pdf = np.exp(-(L_s - L_mean)**2 / (2 * sigma_L**2))
    n_init = pdf * m_seed / (rho_c * kv * np.sum(pdf * L_s**3 * dL_sim))     # seeds scaled to m_seed

    def rhs_sim(t, y):
        f_s = y[:N]                                     # size distribution [#/(μm·kg)]
        c_s = y[N]                                      # concentration [g/kg]

        T_s = T_func(t, c_s)                            # temperature from the policy [°C]
        S_s = c_s / solubility(T_s)                     # supersaturation [-]
        G_s = growth_scalar(S_s)                        # [μm/s]
        J_s = nucleation_scalar(S_s) * m_solvent        # [#/s]

        flux = np.empty(N + 1)
        flux[0] = J_s                                   # nuclei enter the first bin
        flux[1:] = G_s * f_s                            # upwind growth flux
        dfdt = (flux[:-1] - flux[1:]) / dL_sim          # in - out for every bin
        dcdt = -rho_c * kv * np.sum(L_s**3 * dfdt) * dL_sim / m_solvent
        return np.concatenate([dfdt, [dcdt, G_s]])      # last entry: dL_shift/dt = G

    t_eval = np.concatenate(([0.0], np.logspace(-1, np.log10(t_end), n_out - 1)))
    y_init = np.concatenate([n_init, [c_init, 0.0]])
    sol_s = solve_ivp(rhs_sim, [0, t_end], y_init, method="LSODA",
                      t_eval=t_eval, rtol=1e-6, atol=1e-8)
    if not sol_s.success:
        print("WARNING: solver failed:", sol_s.message)

    f_t = sol_s.y[:N]
    c_tt = sol_s.y[N]
    shift = sol_s.y[N + 1]                                                  # ∫G dt [μm]
    T_tt = np.array([T_func(tt, cc) for tt, cc in zip(sol_s.t, c_tt)])      # temperature history [°C]

    mom = np.array([(L_s**j) @ f_t * dL_sim for j in range(5)])            # m0..m4 over time
    crystal_mass = rho_c * kv * mom[3]                                     # [g per kg solvent]

    # nuclei number: exact, since the scheme conserves crystal number (only nucleation adds crystals)
    N_nuc = mom[0] - mom[0][0]
    # nuclei mass: crystals below the smallest seed (L_mean - 6σ) after it has grown by L_shift
    L_cut = (L_mean - 6 * sigma_L) + shift                                 # [μm]
    is_nuc = L_s[:, None] < L_cut[None, :]
    mass_nuc = rho_c * kv * np.sum(f_t * L_s[:, None]**3 * is_nuc, axis=0) * dL_sim

    return dict(t=sol_s.t, L=L_s, f=f_t, c=c_tt, T=T_tt, S=c_tt / solubility(T_tt), mom=mom,
                mean_L=mom[1] / mom[0], L43=mom[4] / mom[3], mass=crystal_mass,
                N_nuc=N_nuc, nuc_ratio=N_nuc / mom[0][0], nuc_mass_frac=mass_nuc / crystal_mass)


def summarise(res, label):
    """One-line summary at the final time."""
    print(f"{label:40s} c0 = {res['c'][0]:5.2f} g/kg  S0 = {res['S'][0]:5.2f}  "
          f"T: {res['T'][0]:5.1f} -> {res['T'][-1]:5.1f} °C  mean L = {res['mean_L'][-1]:6.1f} μm  "
          f"mass = {res['mass'][-1]:6.2f} g  nuclei/seeds = {max(res['nuc_ratio'][-1], 0):.2e}  "
          f"nuclei mass = {100 * max(res['nuc_mass_frac'][-1], 0):.2f} %")


cool_c0 = cool_S * solubility(cool_T_start)        # initial concentration for the cooling case [g/kg]
print(f"\nCooling case: start at {cool_T_start:g} °C with c0 = {cool_c0:.2f} g/kg (S = {cool_S:g}), cool to {cool_T_end:g} °C")

scenarios = [
    # label,                                                                       initial c,  temperature policy,                colour
    (f"Base case: T = {T:g} °C, c0 = {c0:g} g/kg",                                  c0,         T_constant(T),                     "tab:purple"),
    (f"Low T case: T = {T_low:g} °C, c0 = {c_T_study:g} g/kg",                     c_T_study,  T_constant(T_low),                 "tab:blue"),
    (f"High T case: T = {T_high:g} °C, c0 = {c_T_study:g} g/kg",                   c_T_study,  T_constant(T_high),                "tab:cyan"),
    (f"High c0 case: T = {T_c_study:g} °C, c0 = {c_high:g} g/kg",                  c_high,     T_constant(T_c_study),             "tab:red"),
    (f"Low c0 case: T = {T_c_study:g} °C, c0 = {c_low:g} g/kg",                    c_low,      T_constant(T_c_study),             "tab:orange"),
    (f"Constant S case: S = {cool_S:g}, T = {cool_T_start:g} → {cool_T_end:g} °C, c0 = {cool_c0:.1f} g/kg",
                                                                                   cool_c0,    T_constant_S(cool_S, cool_T_end),  "tab:green"),
]

print(f"\n===== Scenario comparison at t = {t_compare:.0f} s =====")
scen_results = []
for lab, c_init, T_func, col in scenarios:
    S_start = c_init / solubility(T_func(0.0, c_init))          # check the starting point
    if S_start <= 1:
        print(f"WARNING [{lab}]: S0 = {S_start:.2f} <= 1, undersaturated (no crystallisation, dissolution not modelled)")
    if S_start > S.max():
        print(f"WARNING [{lab}]: S0 = {S_start:.2f} is above the kinetic data range (S <= {S.max():.2f}), kinetics extrapolated")

    res = simulate(c_init, T_func, t_end=t_compare)
    summarise(res, lab)
    scen_results.append((lab, res, col))

# what the constant-S policy demands from the cooling system
res_cool = scen_results[-1][1]
cool_rate_needed = -np.gradient(res_cool["T"], res_cool["t"]) * 60                  # [°C/min]
reached_end = res_cool["T"] <= cool_T_end + 1e-6
t_hold = res_cool["t"][np.argmax(reached_end)] if reached_end.any() else res_cool["t"][-1]
print(f"Constant-S case: S held for {t_hold:.1f} s, max cooling rate required = {cool_rate_needed.max():.1f} °C/min")
T_axis_max = 35.0                                          # [°C] upper limit of the temperature axis in panel (d)
# ================= FOUR-PANEL FIGURE (2 x 2) =================
# (a) PBE vs method of moments   (b) size distribution vs time
# (c) scenario size distributions (d) operating paths on the solubility / metastable-zone diagram

fig, axs = plt.subplots(2, 2, figsize=(7, 5))
axA, axB, axC, axD = axs.ravel()
axA2 = axA.twinx()
fs, fl = 6, 4                                        # label font size, legend font size


# ---------- (a) PBE (ombre = bin length) vs method of moments ----------
n = len(bin_lengths)
blue, red = plt.cm.Blues(np.linspace(0.35, 0.95, n)), plt.cm.Reds(np.linspace(0.35, 0.95, n))
lw = np.linspace(1.5, 0.6, n)
dot = dict(marker="o", markersize=3.5, markerfacecolor="#00e000", markeredgecolor="k", markeredgewidth=0.5)
for k, dL_i in enumerate(bin_lengths):
    m = results[dL_i][1]
    axA.plot(t_out, results[dL_i][2], color=blue[k], lw=lw[k])
    axA2.plot(t_out, m[1] / m[0], color=red[k], lw=lw[k])
axA.plot(t_out, sol_mom.y[4], "k--", lw=0.8, zorder=5, markevery=[80, 170, 260, 350, 440], **dot)
axA2.plot(t_out, sol_mom.y[1] / sol_mom.y[0], "k--", lw=0.8)
axA.axhline(c_star, color="grey", lw=0.6, ls=":")
axA.set_xscale("log")
axA.set_xlabel("Time [s]", fontsize=fs)
axA.set_ylabel("Concentration [g/kg]", fontsize=fs, color=blue[-1])
axA2.set_ylabel("Mean length, m1/m0 [μm]", fontsize=fs, color=red[-1])
axA.tick_params(axis="y", colors=blue[-1]); axA2.tick_params(axis="y", colors=red[-1])
bl = f"{bin_lengths[0]:g}→{bin_lengths[-1]:g} μm bins"
axA.legend([Line2D([0], [0], color=blue[0], lw=1.2), Line2D([0], [0], color=red[0], lw=1.2),
            Line2D([0], [0], color="k", ls="--", lw=0.8, **dot)],
           [f"Liquid, PBE {bl}", f"Solid, PBE {bl}", "Method of moments"],
           fontsize=fl, loc="center right", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axA.set_title("(a) PBE vs method of moments", fontsize=7)

# ---------- (b) size distribution at different times (PBE) ----------
def tlabel(s):
    return f"{s:g} s" if s < 60 else (f"{s/60:g} min" if s < 3600 else f"{s/3600:g} h")
t_show = [s for s in [10, 60, 300, 600, 1800, 3600, 86400] if s <= t_out[-1] * 1.001]   # only times the run reaches
cols = plt.cm.Blues(np.linspace(0.3, 0.95, len(t_show)))
axB.plot(L, n0, "k--", lw=0.8, label="Seed (t = 0)")
for k, ts in enumerate(t_show):
    axB.plot(L, sol.y[:N_bin, np.argmin(np.abs(t_out - ts))], color=cols[k], lw=1.0, label=f"t = {tlabel(ts)}")
axB.set(xlim=(0, 300), ylim=(0, None))
axB.set_xlabel("Crystal length, L [μm]", fontsize=fs)
axB.set_ylabel("Number density [# / μm]", fontsize=fs)
axB.legend(fontsize=fl, loc="upper right", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axB.grid(alpha=0.3)
axB.set_title("(b) Size distribution vs time", fontsize=7)

# ---------- (c) scenario size distributions at t_compare ----------
for lab, res, col in scen_results:
    axC.plot(res["L"], res["f"][:, -1], color=col, lw=1.0, label=lab)
axC.plot(L, n0, ":", color="grey", lw=0.8, label="Seeds (t = 0)")
axC.set_xlim(0, 350)
axC.set_ylim(0, 1.5 * max(np.max(res["f"][:, -1]) for _, res, _ in scen_results))   # room for the legend
axC.set_xlabel("Crystal length, L [μm]", fontsize=fs)
axC.set_ylabel("Number density, f(L) [#/(μm·kg)]", fontsize=fs)
axC.legend(fontsize=fl, loc="upper right", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axC.grid(alpha=0.3)
axC.set_title(f"(c) Scenario size distributions at t = {t_compare:.0f} s", fontsize=7)

# ---------- (d) operating paths on the solubility curve and metastable zone ----------
plot_msz(axD, [(res["T"], res["c"], lab, col) for lab, res, col in scen_results],
         T_lo=0, T_hi=T_axis_max, headroom=1.7)
for ln in axD.lines:                                  # same pen thickness as panels (a)-(c)
    ln.set_linewidth(1.2 if ln.get_linestyle() == "-" and ln.get_color() == "k" else 1.0)
    ln.set_markersize(3.5)
for ann in axD.texts:
    ann.set_fontsize(5)
    if hasattr(ann, "arrow_patch") and ann.arrow_patch is not None:
        ann.arrow_patch.set_linewidth(0.8)
        ann.arrow_patch.set_mutation_scale(5)
axD.get_legend().remove()                            # rebuild the legend at the same size as (a)-(c), with shorter band labels
h, lab_all = axD.get_legend_handles_labels()
lab_all[1] = f"Nucleation band (S = {S_lim.min():.2f}–{S_lim.max():.2f})"
lab_all[2] = f"1 % of seeds nucleated (S = {S_lim[2]:.2f})"
axD.legend(h, lab_all, fontsize=fl, loc="upper left", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axD.set_xlabel("Temperature [°C]", fontsize=fs)
axD.set_ylabel("Concentration [g/kg]", fontsize=fs)
axD.set_title("(d) Operating paths and metastable zone", fontsize=7)

for ax in (axA, axA2, axB, axC, axD):
    ax.tick_params(labelsize=5.5)
plt.tight_layout()
plt.savefig(here / "four_panel_figure.png", dpi=300)
print("saved four_panel_figure.png")
# ================= ADD-ON: resize individual graphs + sharper output =================
W_SCALE = 2/3       # width of individual graphs (1 = unchanged)
H_SCALE = 2/3       # height of individual graphs (1 = unchanged)
DPI_OUT = 600       # output resolution: sharper labels, physical size unchanged

# figure number (order of creation in the script) -> (file name, resize?)
fig_files = {
    1: ("seeds",             True),
    2: ("psd_final",         True),
    3: ("moments_check",     True),
    4: ("mom_vs_pbe",        True),
    5: ("temperature_study", True),
    6: ("psd_times",         True),
    8: ("four_panel_figure", False),    # stays 7 x 5 in (brief maximum)
}

for num, (name, resize) in fig_files.items():
    fig_i = plt.figure(num)                          # re-open the existing figure
    if resize:
        w, h = fig_i.get_size_inches()
        fig_i.set_size_inches(w * W_SCALE, h * H_SCALE, forward=True)
        fig_i.tight_layout()
    fig_i.savefig(here / f"{name}.png", dpi=DPI_OUT)
    fig_i.savefig(here / f"{name}.pdf")              # vector copy: text is sharp at any zoom
    w, h = fig_i.get_size_inches()
    print(f"saved {name}.png/.pdf  ({w:.2f} x {h:.2f} in, {DPI_OUT} dpi)")
# ============================================================================================
# REPLACEMENT BLOCK: paste in place of everything from the line
#     print(f"\n===== Scenario comparison at t = {t_compare:.0f} s =====")
# to the end of your script. It also defines the 1 °C/min cooling case, so it works with older copies of the script.
#
# Draws ONE 2 x 2 figure (7 x 5 in, all four panels the same size):
#   (a) PBE vs method of moments     (b) size distribution vs time     <- your code, unchanged
#   (c) mean length vs c0 and T      (d) operating paths + MSZ         <- your new code, unchanged
# The governing equations (PBE, solute balance, method of moments) are added as small text on panels (a) and (b).
# The old "scenario size distributions" and old "operating paths" panels are removed.
# ============================================================================================

# ---------- 1 °C/min cooling case, colours and scenario list (as in your latest script; safe to repeat) ----------
cool_T_start = 34.0     # starting temperature [°C]
cool_rate = 1.0         # cooling rate [°C/min]; T is then held at T_c_study once reached

CASE_COLOURS = {"Base": "#e53935",      # red
                "Low T": "#67000d",     # dark maroon
                "High T": "#e0b000",    # mustard yellow
                "High c0": "#7b1fa2",   # purple
                "Low c0": "#00897b",    # teal
                "Cooling": "#1f77b4"}   # blue

def T_linear(T_start, T_end, rate_C_per_min):
    """Linear cooling policy: T falls from T_start at rate_C_per_min, then holds at T_end [°C]."""
    return lambda t, c: max(T_start - rate_C_per_min * t / 60, T_end)

print(f"\nCooling case: c0 = {c_high:g} g/kg, linear cooling {cool_T_start:g} -> {T_c_study:g} °C at {cool_rate:g} °C/min")

scenarios = [
    # label,                                                                      initial c,  temperature policy,                             colour
    (f"Base case: T = {T:g} °C, c0 = {c0:g} g/kg",                                 c0,         T_constant(T),                                  CASE_COLOURS["Base"]),
    (f"Low T case: T = {T_low:g} °C, c0 = {c_T_study:g} g/kg",                    c_T_study,  T_constant(T_low),                              CASE_COLOURS["Low T"]),
    (f"High T case: T = {T_high:g} °C, c0 = {c_T_study:g} g/kg",                  c_T_study,  T_constant(T_high),                             CASE_COLOURS["High T"]),
    (f"High c0 case: T = {T_c_study:g} °C, c0 = {c_high:g} g/kg",                 c_high,     T_constant(T_c_study),                          CASE_COLOURS["High c0"]),
    (f"Low c0 case: T = {T_c_study:g} °C, c0 = {c_low:g} g/kg",                   c_low,      T_constant(T_c_study),                          CASE_COLOURS["Low c0"]),
    (f"Cooling case: T = {cool_T_start:g} → {T_c_study:g} °C at {cool_rate:g} °C/min, c0 = {c_high:g} g/kg",
                                                                                  c_high,     T_linear(cool_T_start, T_c_study, cool_rate),   CASE_COLOURS["Cooling"]),
]

print(f"\n===== Scenario comparison at t = {t_compare:.0f} s =====")
scen_results = []
for lab, c_init, T_func, col in scenarios:
    S_start = c_init / solubility(T_func(0.0, c_init))          # check the starting point
    if S_start <= 1:
        print(f"WARNING [{lab}]: S0 = {S_start:.2f} <= 1, undersaturated (no crystallisation, dissolution not modelled)")
    if S_start > S.max():
        print(f"WARNING [{lab}]: S0 = {S_start:.2f} is above the kinetic data range (S <= {S.max():.2f}), kinetics extrapolated")

    res = simulate(c_init, T_func, t_end=t_compare)
    summarise(res, lab)
    scen_results.append((lab, res, col))

# ---------- key values for each case at t_compare ----------
print(f"\n===== Key values at t = {t_compare:.0f} s =====")
print(f"{'Case':58s} {'S0':>5s} {'Yield':>8s} {'Productivity':>14s} {'Fines':>10s} {'Mean L':>8s}")
print(f"{'':58s} {'[-]':>5s} {'[%]':>8s} {'[g/(kg·h)]':>14s} {'[% no.]':>10s} {'[μm]':>8s}")
for lab, res, col in scen_results:
    c_end = res["c"][-1]
    c_star_end = solubility(res["T"][-1])                             # solubility at the final temperature
    yield_pct = 100 * (res["c"][0] - c_end) / (res["c"][0] - c_star_end)   # % of crystallisable solute
    productivity = (res["mass"][-1] - res["mass"][0]) / (t_compare / 3600)  # crystal mass gained per hour
    fines_pct = 100 * max(res["N_nuc"][-1], 0) / res["mom"][0][-1]   # nuclei as % of all crystals
    print(f"{lab:58s} {res['S'][0]:5.2f} {yield_pct:8.1f} {productivity:14.2f} {fines_pct:10.3f} {res['mean_L'][-1]:8.1f}")
print("Yield = % of the crystallisable solute (c0 - c* at the final T) crystallised by t_compare")
print("Productivity = crystal mass gained per kg solvent per hour over t_compare")
print("Fines = nuclei as % of the total crystal number in the final product")

# ---------- settings and helper for the sensitivity map (unchanged) ----------
from scipy.optimize import brentq
from matplotlib.lines import Line2D

sens_T_lines = [5, 15, 25, 35]            # isothermal temperatures shown [°C]
sens_c_grid = np.linspace(2, 30, 225)     # initial concentrations [g/kg]
sens_fines_lim = 1.0                      # design limit: fines as % of crystal number in the final product
sens_T_locus = np.linspace(0, 35, 36)     # temperatures used to trace the design-limit line [°C]

ms_seed0 = [np.sum(n0 * L**j * dL) for j in range(4)]          # seed moments m0..m3
L_seed_mean = ms_seed0[1] / ms_seed0[0]                        # mean seed length [μm]

def run_mom2(c_init, T_func, t_end=t_compare):
    """Two-population method of moments with temperature policy T_func(t, c).
       Returns: mean seed-grown length [μm], mean length of all crystals [μm], fines [% of number]."""
    def rhs(t, y):
        ms, mn, c = y[0:4], y[4:8], y[8]
        S_now = c / solubility(T_func(t, c))
        G_now = growth_scalar(S_now)
        J_now = nucleation_scalar(S_now) * m_solvent
        dms = np.zeros(4); dmn = np.zeros(4)
        dmn[0] = J_now                                         # nuclei only appear in the nuclei population
        for k in range(1, 4):
            dms[k] = k * G_now * ms[k-1]
            dmn[k] = k * G_now * mn[k-1]
        dcdt = -rho_c * kv * (dms[3] + dmn[3]) / m_solvent
        return np.concatenate([dms, dmn, [dcdt]])
    sol_m = solve_ivp(rhs, (0, t_end), np.concatenate([ms_seed0, np.zeros(4), [c_init]]),
                      method="LSODA", rtol=1e-8, atol=1e-12, max_step=10.0)
    y = sol_m.y[:, -1]
    m0_all = y[0] + y[4]
    return y[1] / y[0], (y[1] + y[5]) / m0_all, 100 * y[4] / m0_all

# ================= ONE FIGURE, 2 x 2, all panels the same size =================
fig, axs = plt.subplots(2, 2, figsize=(7, 5))
axA, axB, axD, axC = axs.ravel()                     # bottom row swapped: sensitivity map = (c), operating paths = (d)
axA2 = axA.twinx()
fs, fl = 6, 4                                        # label font size, legend font size

# ---------- (a) PBE (ombre = bin length) vs method of moments ----------
n = len(bin_lengths)
blue, red = plt.cm.Blues(np.linspace(0.35, 0.95, n)), plt.cm.Reds(np.linspace(0.35, 0.95, n))
lw = np.linspace(1.5, 0.6, n)
dot = dict(marker="o", markersize=3.5, markerfacecolor="#00e000", markeredgecolor="k", markeredgewidth=0.5)
for k, dL_i in enumerate(bin_lengths):
    m = results[dL_i][1]
    axA.plot(t_out, results[dL_i][2], color=blue[k], lw=lw[k])
    axA2.plot(t_out, m[1] / m[0], color=red[k], lw=lw[k])
axA.plot(t_out, sol_mom.y[4], "k--", lw=0.8, zorder=5, markevery=[80, 170, 260, 350, 440], **dot)
axA2.plot(t_out, sol_mom.y[1] / sol_mom.y[0], "k--", lw=0.8)
axA.axhline(c_star, color="grey", lw=0.6, ls=":")
axA.set_xscale("log")
axA.set_xlabel("Time [s]", fontsize=fs)
axA.set_ylabel("Concentration [g/kg]", fontsize=fs, color=blue[-1])
axA2.set_ylabel("Mean length, m1/m0 [μm]", fontsize=fs, color=red[-1])
axA.tick_params(axis="y", colors=blue[-1]); axA2.tick_params(axis="y", colors=red[-1])
bl = f"{bin_lengths[0]:g}→{bin_lengths[-1]:g} μm bins"
axA.legend([Line2D([0], [0], color=blue[0], lw=1.2), Line2D([0], [0], color=red[0], lw=1.2),
            Line2D([0], [0], color="k", ls="--", lw=0.8, **dot)],
           [f"Liquid, PBE {bl}", f"Solid, PBE {bl}", "Method of moments"],
           fontsize=fl, loc="center right", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axA.set_title("(a) PBE vs method of moments", fontsize=7)

# ---------- (b) size distribution at different times (PBE) ----------
def tlabel(s):
    return f"{s:g} s" if s < 60 else (f"{s/60:g} min" if s < 3600 else f"{s/3600:g} h")
t_show = [s for s in [10, 60, 300, 600, 1800, 3600, 86400] if s <= t_out[-1] * 1.001]   # only times the run reaches
cols = plt.cm.Blues(np.linspace(0.3, 0.95, len(t_show)))
axB.plot(L, n0, "k--", lw=0.8, label="Seed (t = 0)")
for k, ts in enumerate(t_show):
    axB.plot(L, sol.y[:N_bin, np.argmin(np.abs(t_out - ts))], color=cols[k], lw=1.0, label=f"t = {tlabel(ts)}")
axB.set(xlim=(0, 300), ylim=(0, None))
axB.set_xlabel("Crystal length, L [μm]", fontsize=fs)
axB.set_ylabel("Number density [# / μm]", fontsize=fs)
axB.legend(fontsize=fl, loc="upper right", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axB.grid(alpha=0.3)
axB.set_title("(b) Size distribution vs time", fontsize=7)

# ---------- (c) operating paths on the solubility curve and metastable zone (your new code) ----------
ax = axC                                                   # was: fig, ax = plt.subplots(figsize=(7, 5))
T_axis_max = 35.0                                          # [°C] upper limit of the temperature axis
plot_msz(ax, [(res["T"], res["c"], lab, col) for lab, res, col in scen_results], T_lo=0, T_hi=T_axis_max, headroom=1.3)
ax.set_title("Operating paths relative to the solubility curve and metastable zone", fontsize=10)

# ---------- (d) sensitivity: mean crystal length vs c0 and T (your new code) ----------
print("\n===== Sensitivity map (this takes ~1 min) =====")
T_cols = plt.cm.Blues(np.linspace(0.95, 0.4, len(sens_T_lines)))   # cold = dark blue, warm = light blue

ax = axD                                                           # was: fig, ax = plt.subplots(figsize=(7.5, 5.5))
lim_c, lim_L = [], []
for Tv, col in zip(sens_T_lines, T_cols):
    cc = sens_c_grid[sens_c_grid / solubility(Tv) > 1.0]
    out = np.array([run_mom2(c, T_constant(Tv)) for c in cc])
    L_sd, L_all, fines = out[:, 0], out[:, 1], out[:, 2]
    ax.plot(cc, L_sd, "-", color=col, lw=2.0)                      # seed-grown crystals only
    ax.plot(cc, L_all, "--", color=col, lw=1.4)                    # all crystals
    idx = np.where(np.diff((fines > sens_fines_lim).astype(int)) == 1)[0]
    if len(idx):                                                   # where this temperature reaches the limit
        j = idx[0]
        cx = np.interp(sens_fines_lim, [fines[j], fines[j+1]], [cc[j], cc[j+1]])
        lim_c.append(cx); lim_L.append(np.interp(cx, cc, L_sd))

# design-limit line: c0 where fines reach the limit, traced continuously over 0-35 °C
loc_c, loc_L = [], []
for Tv in sens_T_locus:
    excess = lambda c: run_mom2(c, T_constant(Tv))[2] - sens_fines_lim
    c_lo, c_hi = 1.2 * solubility(Tv), 40.0
    if excess(c_lo) < 0 < excess(c_hi):
        c_lim = brentq(excess, c_lo, c_hi, xtol=1e-3)
        loc_c.append(c_lim); loc_L.append(run_mom2(c_lim, T_constant(Tv))[0])
lim_colour = "#3b5323"                                              # dark olive green
ax.plot(loc_c, loc_L, "-.", color=lim_colour, lw=2.0, zorder=6)
ax.plot(lim_c, lim_L, "D", color=lim_colour, ms=6, mec="k", mew=0.6, zorder=6)

# isothermal operating cases (mean of all crystals = actual product), coloured as in the scenario figure
case_list = [("Base", T, c0), ("Low T", T_low, c_T_study), ("High T", T_high, c_T_study),
             ("High c0", T_c_study, c_high), ("Low c0", T_c_study, c_low)]
for lab, Tp, cp in case_list:
    if cp / solubility(Tp) <= 1:
        continue                                                   # undersaturated: nothing to plot
    Ls, La, fn = run_mom2(cp, T_constant(Tp))
    print(f"{lab:8s} T = {Tp:5.1f} °C  c0 = {cp:5.1f} g/kg  seed-grown = {Ls:6.1f} μm  "
          f"all crystals = {La:6.1f} μm  fines = {fn:5.2f} % (number)")
    ax.plot(cp, La, "o", color=CASE_COLOURS[lab], mec="k", mew=0.6, ms=7, zorder=7)
    off = (5, -13) if lab == "High c0" else (6, -11)
    ax.annotate(f"{lab} ({Tp:g} °C)", (cp, La), xytext=off, textcoords="offset points", fontsize=7, zorder=7,
                color=CASE_COLOURS[lab], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

ax.axhline(L_seed_mean, color="grey", lw=0.8, ls=":")              # mean seed length
ax.set(xlabel="Initial concentration, c0 [g/kg]", ylabel=f"Mean crystal length at {t_compare:.0f} s [μm]",
       xlim=(sens_c_grid[0], sens_c_grid[-1]), ylim=(L_seed_mean - 5, 300))
ax.grid(alpha=0.3)

h = [Line2D([0], [0], color=c, lw=2.2) for c in T_cols]
l = [f"T = {Tv} °C" for Tv in sens_T_lines]
h += [Line2D([0], [0], color="k", lw=2.0), Line2D([0], [0], color="k", lw=1.4, ls="--"),
      Line2D([0], [0], color=lim_colour, lw=2.0, ls="-.", marker="D", mec="k", mew=0.6, ms=5),
      Line2D([0], [0], marker="o", color=CASE_COLOURS["Base"], mec="k", mew=0.6, ls="", ms=6)]
l += ["Seed-grown crystals only", "All crystals",
      f"Design limit: fines = {sens_fines_lim:g}% of crystals\nin final product (by number)", "Isothermal cases (as Fig. d)"]
ax.legend(h, l, fontsize=6.8, loc="upper left", ncol=2, framealpha=0.95, columnspacing=1.0,
          handlelength=1.8, labelspacing=0.35)
ax.set_title(f"Effect of initial concentration and temperature on mean crystal length\n"
             f"(isothermal, t = {t_compare:.0f} s, {m_seed:g} g seeds)", fontsize=10)

# ================= FIT (c) AND (d) TO THE SAME PANEL SIZE AS (a) AND (b) =================
# Only text sizes, line widths, legends and titles are scaled down here; the plotting code above is untouched.

# ---------- (c) ----------
for ln in axC.lines:                                  # same pen thickness as panels (a), (b)
    ln.set_linewidth(1.2 if ln.get_linestyle() == "-" and ln.get_color() == "k" else 1.0)
    ln.set_markersize(3.5)
for ann in axC.texts:
    ann.set_fontsize(5)
    if hasattr(ann, "arrow_patch") and ann.arrow_patch is not None:
        ann.arrow_patch.set_linewidth(0.8)
        ann.arrow_patch.set_mutation_scale(5)
axC.set_ylim(0, axC.get_ylim()[1] * 1.9 / 1.3)        # extra headroom for the legend (headroom 1.3 -> 1.9)
axC.get_legend().remove()                             # rebuild the legend at the same size as (a), (b), with shorter band labels
h_c, l_c = axC.get_legend_handles_labels()
l_c[1] = f"Nucleation band (S = {S_lim.min():.2f}–{S_lim.max():.2f})"
l_c[2] = f"1 % of seeds nucleated (S = {S_lim[2]:.2f})"
axC.legend(h_c, l_c, fontsize=fl, loc="upper left", handlelength=1.5, borderpad=0.3, labelspacing=0.25)
axC.set_title("(d) Operating paths and metastable zone", fontsize=7)

# ---------- (d) ----------
for ln in axD.lines:
    ln.set_linewidth(ln.get_linewidth() * 0.5)
    ln.set_markersize(ln.get_markersize() * 0.5)
for txt in axD.texts:
    txt.set_fontsize(4.5)
axD.get_legend().remove()
axD.legend(h, l, fontsize=fl, loc="upper left", ncol=2, framealpha=0.95, columnspacing=0.8,
           handlelength=1.8, borderpad=0.3, labelspacing=0.25)
for lh in axD.get_legend().get_lines():
    lh.set_linewidth(lh.get_linewidth() * 0.5)
    lh.set_markersize(lh.get_markersize() * 0.5)
axD.set_title("(c) Mean crystal length vs c0 and T", fontsize=7)

for ax_ in (axC, axD):
    ax_.xaxis.label.set_fontsize(fs)
    ax_.yaxis.label.set_fontsize(fs)

# ================= EQUATIONS ON PANELS (a) AND (b) =================
eq_fs, eq_head_fs = 5, 4.5                            # equation and heading font sizes

def eq_text(ax, x, y, s, head=False):
    """Small equation (or heading) at axes coordinates (x, y); the white backing keeps it clear over grid lines."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=eq_head_fs if head else eq_fs, ha="left", va="center",
            zorder=11, fontweight="bold" if head else "normal",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

def eq_num(ax, x, y, s):
    """Equation number, right-aligned at axes coordinates (x, y)."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=eq_fs, ha="right", va="center", zorder=11,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

# ---------- (a): method of moments (drawn on axA2 so it sits above both sets of curves) ----------
eq_text(axA2, 0.04, 0.66, "Solid phase (MoM)", head=True)
eq_text(axA2, 0.04, 0.56, r"$\frac{\mathrm{d}m_0}{\mathrm{d}t}=J$")
eq_text(axA2, 0.04, 0.42, r"$\frac{\mathrm{d}m_j}{\mathrm{d}t}=jGm_{j-1}\quad\forall\, j\geq1$")
axA2.plot([0.335, 0.335], [0.37, 0.61], transform=axA2.transAxes, color="k", lw=0.4, zorder=11)   # bracket: one number for the moment equations
eq_num(axA2, 0.395, 0.49, "(3)")

# ---------- (b): population balance and solute balance ----------
eq_text(axB, 0.70, 0.58, "Solid phase (PBE)", head=True)
eq_text(axB, 0.70, 0.47, r"$\frac{\partial f}{\partial t}+\frac{\partial (Gf)}{\partial L}=B-D$")
eq_text(axB, 0.70, 0.33, "Liquid phase", head=True)
eq_text(axB, 0.70, 0.22, r"$\frac{\mathrm{d}c}{\mathrm{d}t}=-\rho_c k_v\frac{\mathrm{d}m_3}{\mathrm{d}t}$")
eq_num(axB, 0.985, 0.47, "(1)")                       # PBE (solid phase)
eq_num(axB, 0.985, 0.22, "(2)")                       # solute balance (liquid phase)

for ax_ in (axA, axA2, axB, axC, axD):
    ax_.tick_params(labelsize=5.5)
plt.tight_layout()
plt.savefig(here / "four_panel_figure.png", dpi=600)
plt.savefig(here / "four_panel_figure.pdf")            # vector copy: text stays sharp at any zoom
print("saved four_panel_figure.png / .pdf")
# ===== conditions table: centred between the four panels, nudged right =====
def add_figure_table(fig, fontsize=3.2, width=0.18, height=0.11, x_shift=0.03):
    rows = [
        ["Seed\ndistribution",          "Normal, mean 100 µm,\nσ = 10 µm"],
        ["Seed mass",                   "1.0 g"],
        ["Initial\nconcentration, c₀",  "8.0 g/kg solvent"],
        ["Temperature, T",              "15 °C"],
    ]
    ax_t = fig.add_axes([0.5 + x_shift - width / 2, 0.5 - height / 2, width, height])
    ax_t.axis("off")
    ax_t.set_zorder(20)
    tbl = ax_t.table(cellText=rows, colLabels=["Parameter", "Initial Operating Condition"],
                     colWidths=[0.42, 0.58], cellLoc="left", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(0.25)
        cell.set_edgecolor("0.4")
        cell.set_facecolor("#eeeeee" if r == 0 else "white")
        cell.PAD = 0.04
        if r == 0:
            cell.set_text_props(weight="bold")
    return ax_t

fig_four = plt.figure(8)
fig_four.subplots_adjust(hspace=0.6)                     # slightly more gap for the taller table
add_figure_table(fig_four)
fig_four.text(0.5 + 0.03, 0.5 - 0.105 / 2 - 0.008, "Table 1: Operating conditions", ha="center", va="top", fontsize=3.2)
fig_four.savefig(here / "four_panel_figure.png", dpi=600)
fig_four.savefig(here / "four_panel_figure.pdf")
print("saved four_panel_figure with centred conditions table")