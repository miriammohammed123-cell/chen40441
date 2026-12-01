import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit      # nonlinear fitting
from scipy.integrate import solve_ivp     # time integration (method of lines + moments)
from scipy.stats import linregress        # quick linear fits on log data + R²
import warnings

#import data
data_path = Path(__file__).parent.parent / "SoF-Coursework-26-27-KineticData.csv"
df = pd.read_csv(data_path)
df.columns = ["S", "G", "Nuc_rate"]

# Initial/Operating conditions
c0 = 8.0                # initial concentration [g/kg]
T = 15.0                # temperature [°C]

# Seed parameters (normal distribution)
L_mean = 100.0          # average seed length [µm]
sigma1 = 10.0           # standard deviation of seed length [µm]
m0 = 1.0                # seed mass [g]

# Particle properties
rho_c = 1.11e-12        # crystal density [g/µm^3]
kv = np.pi / 4          # volume shape factor, cylinder [-]

# Numerical parameters (spatial discretisation)
L_max = 500.0           # maximum length [µm]
dL = 1.0                # bin length [µm]
t_max = 86400.0         # simulation time [s] (= 24 h)

# Solubility: c* = a * exp(b*T)
a = 3.37                # [g/kg]
b = 0.0359              # [1/°C]



#Fitting function of G to S
S = df["S"].to_numpy()   # supersaturation [-]
G = df["G"].to_numpy()   # growth rate [µm/s]
J = df["Nuc_rate"].to_numpy()   # nucleation rate [#/(s·kg)]

#print (S)
#print (G)


#=========================Growth Rate (Elias)==============================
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
print(f"R² of growth_fuction= {R2:.5f}")




#===================Nucleation fucntion  (miriam)=========================
x = []   # 1 / ln(S)^2
y = []   # ln(B)

for i in range(len(df)):
    if j[i]>0 and S[i]>1:
        x.append(1/(np.log(S[i])**2))
        y.append(np.log(J[i]))

x=np.array(x)
y=np.array(y)
slope,intercept=np.polyfit(x,y,1)
r=np.corrcoef(x,y)[0,1]
A=np.exp(intercept)
B=-slope
print(f"A = {A:.4e}")
print(f"B = {B:.4f}")
print(f" r^2 of Nuc_rate= {r**2:.6f}")
