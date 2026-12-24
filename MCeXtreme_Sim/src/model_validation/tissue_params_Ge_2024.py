import pandas as pd
import tissue_model.exp_data as exp


# Iino 2003 optical properties for the Ge 2024 simulation.
wavelength_range = range(1000, 1701)

glass_mu_a_sim = 0.0
glass_mu_s_sim = 0.0
glass_g_sim = 1.0
glass_n_sim = 1.4

# Epidermis
epi_mu_a_sim = exp.Iino_epidermis_mu_a.loc[1000:1700]
epi_g_sim = pd.Series(0.9, index=wavelength_range)
epi_n_sim = 1.37
epi_mu_s_sim = exp.Iino_epidermis_mu_red_s.loc[1000:1700] / (1 - epi_g_sim)

# Dermis
derm_mu_a_sim = exp.Iino_dermis_mu_a.loc[1000:1700]
derm_g_sim = pd.Series(0.9, index=wavelength_range)
derm_n_sim = 1.37
derm_mu_s_sim = exp.Iino_dermis_mu_red_s.loc[1000:1700] / (1 - derm_g_sim)

# Subcutaneous tissue
sub_mu_a_sim = exp.Iino_subcutaneous_mu_a.loc[1000:1700]
sub_g_sim = pd.Series(0.9, index=wavelength_range)
sub_n_sim = 1.37
sub_mu_s_sim = exp.Iino_subcutaneous_mu_red_s.loc[1000:1700] / (1 - sub_g_sim)
