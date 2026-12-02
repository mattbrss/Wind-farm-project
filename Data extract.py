from floris import FlorisModel, WindRose
import numpy as np
from scipy.stats import weibull_min
import matplotlib.pyplot as plt

# From Global Wind Atlas we get a gwa.lib file, to extract data like A and k for the Weinbull we need to use this function
# we use NREL 5MW turbines

filepath = "gwc_point_1.lib"
target_z0 = 0 # I don't know what it is 
target_height = 90 # [m]
D = 126 # [m]

def read_gwa_lib(filepath, target_z0, target_height):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    n_z0 , n_h , n_sec = map(int, lines[1].split()[:3])
    z0_list = [float(x) for x in lines[2].split()]
    h_list = [float(x) for x in lines[3].split()]

    z0_idx = int(np.argmin(np.abs(np.array(z0_list) - target_z0)))
    h_idx = int(np.argmin(np.abs(np.array(h_list) - target_height)))

    block_size = 1 + 2 * n_h
    block_start = 4 + z0_idx * block_size

    freqs = np.array([float(x) for x in lines[block_start].split()])
    freqs /= freqs.sum()

    A_row = block_start + 1 + 2*h_idx
    k_row = A_row + 1
    A = np.array([float(x) for x in lines[A_row].split()])
    k = np.array([float(x) for x in lines[k_row].split()])

    wind_directions = np.arange(0,360,360 / n_sec)

    return wind_directions, freqs, A, k


wind_dir, sector_freqs, A_params, k_params = read_gwa_lib(filepath,target_z0,target_height)

# Wind speed bins (discretisation)
dU = 1.0
wind_speeds = np.arange(1.0,26.0, dU)
bin_edges = np.arange(0.5,26.5,dU)
bin_edges[0] = 0.0

def weibull_cdf(u, A, k):
    return 1.0 - np.exp(-((u/A)**k))

freq_table = np.zeros((len(wind_dir), len(wind_speeds)))

for i in range(len(wind_dir)):
    cdf_vals = weibull_min.cdf(bin_edges, c = k_params[i], scale = A_params[i]) #weibull_cdf(bin_edges, A_params[i], k_params[i])
    prob_ws = np.diff(cdf_vals)
    freq_table[i, :] = sector_freqs[i]*prob_ws

freq_table /= freq_table.sum()

wind_rose = WindRose(
    wind_directions=wind_dir,
    wind_speeds=wind_speeds,
    freq_table=freq_table,
    ti_table=0.06
)
N = 6 # number of turbines per row and per colum
x , y = np.meshgrid(4 * D * np.arange(0,N,1),
                    4 * D * np.arange(0,N,1))

x = x.flatten()
y = y.flatten()

fmodel = FlorisModel("gch.yaml")
fmodel.set(layout_x=x,layout_y=y,
           wind_data=wind_rose, turbine_type = ["nrel_5MW"], reference_wind_height= target_height)
#print("     x       y")
#a, b = fmodel.get_turbine_layout()
#for _x, _y in zip(a,b):
#    print(f"{_x:6.1f}, {_y:6.1f}")
fmodel.run()
AEP = fmodel.get_farm_AEP()
print(f"Farm AEP: {AEP / 1e9:.3f} GWh")

P_farm = fmodel.get_turbine_powers()*10e-6 # [Mw]

# Cost model
r = 0.06 # [/] 6%
n = 25 # [year]
CRF = r/(1-(1 + r)**(-n))
C_fix = 20 # [M€]
c_cap = 1.3 # [M€/MW]
c_OM = 40e-3 # [M€/MW/year]

LCOE = (CRF*(C_fix + c_cap*P_farm) + c_OM*P_farm)/AEP