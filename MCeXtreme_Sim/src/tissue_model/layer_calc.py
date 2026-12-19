import numpy as np
import pandas as pd
import tissue_model.exp_data as exp
from typing import Literal, NamedTuple


# ==========================================================
# Using Jacques 2013 generic tissue model
# Per layer: (B * S * mu_a_HbO2) + (B * (1-S) * mu_a_Hb) + (W * mu_a_water) + (F * mu_a_fat) + (M * mu_a_melanosome) + baseline
# where B, S, W, F, and M represent blood, oxygen, water, fat, and melanosome compostion of tissue respectively
# ==========================================================


norm_wavelength_nm_np = np.arange(1, 2001, 1)
norm_wavelength_nm = pd.Series(data = norm_wavelength_nm_np, index = norm_wavelength_nm_np)


# Jacques 2013
n_dry = 1.5
n_water = 1.33

# van Gemert 1989, valid for 200nm - 1000nm
g_200_1000 = 0.62 + (0.29 * norm_wavelength_nm.loc[200: 1000] * 10 ** -3)
g_1000_1700 = 0.91

g_200_1000_ser = pd.Series(data = g_200_1000, index = norm_wavelength_nm.loc[200: 1000])
g_1000_1700_ser = pd.Series(data = g_1000_1700, index = norm_wavelength_nm.loc[1001: 1700])

g = pd.concat([g_200_1000_ser, g_1000_1700_ser])

LayerName = Literal[
    "epidermis",
    "dermis",
    "subcutaneous",
]

class LayerReturn(NamedTuple):
    mu_a: pd.Series
    mu_s: pd.Series
    g: pd.Series
    n: float
    mu_red_s: pd.Series

def layer(
    B: float,
    S: float,
    W: float,
    F: float,
    M: float,
    baseline: pd.Series,
    layer: LayerName,
) -> LayerReturn:

    if not (baseline >= 0).all():
        raise ValueError("Negative baseline absorption coefficient detected.")
    if not all(0 <= x <= 1 for x in (B, W, F, M, S)):
        raise ValueError("Tissue fractions and oxygen saturation must be between 0 and 1. Check tissue_model.layer_calc.py.")
    R = 1 - (B + W + F + M) # need R calculated here for uncertainty analysis
    if not(0 <= R <= 1):
        raise ValueError("Residual tissue volume fraction must be between 0 and 1. Check tissue_model.layer_calc.py.")
    mu_a = ( 
    (B * S * exp.Bosschaart_2014_interp_oxy_ser)
    + (B * (1-S) * exp.Bosschaart_2014_interp_deoxy_ser)
    + (W * exp.Fewell_2019_interp_ser) 
    + (F * exp.Veen_Anderson_interp_ser) 
    + (M * exp.Jacques_1998_interp_ser)
    + (R * baseline) # baseline tissue absorption
    ).loc[600:1700]

    # layer specific configuration
    match(layer):
        case "epidermis":
            mu_red_s = exp.Salomatina_epidermis_mu_red_s.loc[600:1700]
        case "dermis":
            mu_red_s = exp.Salomatina_dermis_mu_red_s.loc[600:1700]
        case "subcutaneous":
            mu_red_s = exp.Salomatina_subcutaneous_mu_red_s.loc[600:1700]

    if not ((g < 1) & (g > -1)).all():
        raise ValueError("Anisotropy factor must satisfy -1 < g < 1. Check tissue_model.layer_calc.py.")
    if not (mu_red_s >= 0).all():
        raise ValueError("Negative reduced scattering coefficient detected. Check tissue_model.layer_calc.py.")
    mu_s = mu_red_s / (1 - g.loc[600:1700])


    # Jacques 2013 refractive index
    n = ((1 - W) * n_dry) + W * n_water
    
    if not (mu_a>=0).all():
        raise ValueError("Negative absorption coefficient detected. Check tissue_model.layer_calc.py.")
    if not np.isfinite(mu_a).all():
        raise ValueError("Non-finite absorption coefficient detected. Check tissue_model.layer_calc.py.")
    if not (mu_s>=0).all():
        raise ValueError("Negative scattering coefficient detected. Check tissue_model.layer_calc.py.")
    if not (n>=1):
        raise ValueError("Refractive index less than 1. Check tissue_model.layer_calc.py.")
   
    return LayerReturn(
        mu_a = mu_a, 
        mu_s = mu_s,
        g = g, 
        n = n, 
        mu_red_s = mu_red_s)


