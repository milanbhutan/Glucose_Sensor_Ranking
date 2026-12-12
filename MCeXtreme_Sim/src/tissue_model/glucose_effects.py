import pandas as pd
from paths import MCX_DIR
import matplotlib.pyplot as plt

dmu_s_dCg = -0.0029

df_dmu_a_dCg_600_999 = (
    pd.read_csv(MCX_DIR / "Glucose_Absorption_Data" / "haque2021_linear_glucose_absorption_600_999nm.csv")
    .set_index("wavelength_nm")
    .sort_index()
)

df_dmu_a_dCg_1000_1700 = (
    pd.read_csv(MCX_DIR / "Glucose_Absorption_Data" / "ge2024_dmu_a_dCg.csv")
    .set_index("wavelength_nm")
    .sort_index()
)

df_dmu_a_dCg = pd.concat([df_dmu_a_dCg_600_999, df_dmu_a_dCg_1000_1700])

dmu_a_dCg = df_dmu_a_dCg.loc[:, "dmu_a_dCg_mm_inv_per_mmol_L"]

if __name__ == "__main__":

    plt.figure()
    plt.plot(df_dmu_a_dCg)
    plt.title("$d\mu_a/dC_g$ from Haque 2021 (600 - 999nm)\nand Ge 2024 (1000 - 1700nm)", fontsize = 18)
    plt.xlabel("Wavelength (nm)", fontsize = 18)
    plt.xticks(fontsize = 18)
    plt.ylabel("$d\mu_a/dC_g$", fontsize = 18)
    plt.yticks(fontsize = 18)

    plt.show()