from paths import MCX_DIR
import pandas as pd
import numpy as np

# Hardware values (unchanged)
P_LED = 5e-3
I_dark = 50e-9
R = 10000
T = 298.15
bandwidth = 10
k_fluc = [0, 1e-6, 1e-5, 1e-4, 1e-3]
q = 1.602176634e-19
kB = 1.380649e-23

responsivity = pd.read_csv(
    MCX_DIR / "Photodiodes" / "G10899-02K_responsivity.csv"
).set_index("wavelength_nm")["responsivity_A_per_W"]

i_thermal = np.sqrt(4 * kB * T * bandwidth / R)
i_dark = np.sqrt(2 * q * I_dark * bandwidth)


def detected_current(data):
    """Calculate the photocurrent for one loaded simulation dataset."""
    P_det = P_LED * 10**(data["power_dB"] / 10)
    return P_det.mul(responsivity.reindex(P_det.index), axis=0)


def total_noise(k, I_det):
    """RMS current noise for the supplied photocurrent and LED fluctuation."""
    i_shot = np.sqrt(2 * q * I_det * bandwidth)
    return np.sqrt(i_thermal**2 + i_dark**2 + i_shot**2 + (k * I_det)**2)


def signal_to_noise(data, k):
    I_det = detected_current(data)
    return abs(I_det) / total_noise(k, I_det)
