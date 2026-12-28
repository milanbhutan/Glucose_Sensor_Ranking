"""Fast checks against the constituent means. No GPU or checkpoint files needed."""
import numpy as np
import pytest
from photon_sim import sim_metrics as m
from tissue_model import tissue_params as t, exp_data as exp
from hardware_model import multi_chan, single_chan


@pytest.mark.parametrize("law", m.BLOOD_SCATTERING_MODELS)
def test_local_derivative_and_cache(law):
    B = t.derm_Jacques["blood"]
    s = t.derm_mu_s_sim.loc[1110]
    row = exp.df_Bosschaart_2014.set_index("wavelength_nm").loc[1110]
    b = row["mu_s_compiled_oxy_mm-1"]
    if law == "reduced_fixed_g":
        b *= (1 - row["g_compiled_oxy"]) / (1 - t.derm_g_sim.loc[1110])
    if law == "ge":
        expected = s / B
    else:
        tissue = (s - B * b) / (1 - B)
        h = 1e-5
        expected = ((1 - B - h) * tissue + (B + h) * b - s) / h
    assert m.blood_scattering_derivative(law).loc[1110] == pytest.approx(expected)
    data = m.load_case_metrics("D", scattering_model=law)
    np.testing.assert_allclose(m.blood_interference_calc(data=data), data["dA_dB"])
    original = m.load_case_metrics("D")
    np.testing.assert_allclose(m.blood_detection_error(.001, data=original, scattering_model=law),
                               m.blood_detection_error(.001, data=data))
    np.testing.assert_allclose(m.blood_detection_error(0, data=data), 0)
    np.testing.assert_allclose(data["dA_dCg_total"], original["dA_dCg_total"])


def test_equal_anisotropy(monkeypatch):
    blood = exp.df_Bosschaart_2014.copy()
    blood.loc[blood.wavelength_nm == 1110, "g_compiled_oxy"] = t.derm_g_sim.loc[1110]
    monkeypatch.setattr(exp, "df_Bosschaart_2014", blood)
    assert m.blood_scattering_derivative("lapitan").loc[1110] == pytest.approx(
        m.blood_scattering_derivative("reduced_fixed_g").loc[1110])


@pytest.mark.parametrize("law,nm,mm,score,noise", [
    ("ge", 1110, 1.4, 5.695592, 2.684319),
    ("lapitan", 1050, 0.8, .304477, 6.915064),
    ("reduced_fixed_g", 1100, 0.5, .240567, 77.095467),
])
def test_paper_example(law, nm, mm, score, noise):
    r = single_chan.run_single_channel(k_values=[1e-4], scattering_model=law, show=False)
    q = r["C_gmin_tot"][1e-4].loc[1000:]
    assert q.stack().idxmin() == (nm, f"SDS_{mm}mm")
    assert q.min().min() == pytest.approx(score, abs=1e-6)
    rows = multi_chan.run_multi_channel(scattering_model=law)
    assert rows[0]["glucose_noise_mmol_L"] == pytest.approx(noise, abs=1e-6)
    for row in rows:
        np.testing.assert_allclose(row["S_combined"], [1, 0, 0], atol=3e-9)
        assert row["glucose_noise_mmol_L"] == pytest.approx(
            np.linalg.norm(row["weights"] * row["absorbance_noise"]))


def test_invalid_law():
    with pytest.raises(ValueError):
        m.blood_scattering_derivative("unknown")
