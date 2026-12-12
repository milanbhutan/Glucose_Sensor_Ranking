from paths import MCX_DIR
import pandas as pd

## ======== HARDWARE VALUES ========
P_LED = 5e-3                                    # W
I_dark = 50e-9                                  # A
R = 10000                                       # ohms
T = 298.15            
bandwidth = 10                                  # Hz
k_fluc = [0, 1e-6, 1e-5, 1e-4, 1e-3]            # 0% to 0.1% LED Fluctuation assumption
responsivity =  (pd.read_csv(MCX_DIR / "Photodiodes" / "G10899-02K_responsivity.csv")
                  .set_index("wavelength_nm")
                  )                             # A/W
q = 1.602176634e-19                             # Coloumb charge
kB = 1.380649e-23                               # Boltzmann constant

