"""Sections V-A to V-C. Reproduce parameter tables, sensitivity components and multichannel noise."""
import contextlib
import numpy as np
import pandas as pd
from paths import analysis_DIR
import photon_sim.sim_config as cfg
import photon_sim.sim_metrics as met
from hardware_model import multi_chan as multi, hardware as hw
from analysis import param_sens as par
from tissue_model import tissue_params as t, exp_data as exp
from analysis.paper_metrics import output_folder



def run(o, *, scattering_model="ge", sweep=None):

    def save(name, x):
        pd.DataFrame(x).to_csv(o / (name + '.csv'), index=False)

    def same(a, b):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True)
    with (o / 'framework_output.txt').open('w', encoding='utf8') as f, contextlib.redirect_stdout(f):
        r = sweep if sweep is not None else par.run_parameter_sensitivity(
            output_dir=o, show=False, scattering_model=scattering_model)
        m = multi.run_multi_channel('D', k=0.0001, scattering_model=scattering_model)
    if scattering_model == "ge":
        for name in ("candidate_region", "scenario_winners_full", "winner_counts_full",
                     "scenario_winners_ge_1000nm", "winner_counts_ge_1000nm"):
            p = analysis_DIR / "parameter_sensitivity_results" / (name + ".csv")
            pd.testing.assert_frame_equal(pd.read_csv(o / p.name), pd.read_csv(p), check_exact=False, rtol=1e-10, atol=1e-12)
        print('All five parameter-sweep tables match')
    D = met.load_case_metrics('D', scattering_model=scattering_model)
    ans = []
    for rec in m:
        wave = rec['wavelengths']
        col = rec['SDS']
        weights = rec['weights']
        f = lambda v: v.loc[wave, col].to_numpy()
        # Independent equation check using the published hardware constants.
        I = 0.005 * hw.responsivity.loc[wave].values * 10 ** (f(D['power_dB']) / 10)
        sigma = np.sqrt((4 * 1.380649e-23 * 298.15 * 10 / 10000 + 2 * 1.602176634e-19 * (I + 5e-08) * 10) / I ** 2 + 1e-08)
        same(sigma, rec['absorbance_noise'])
        S = np.stack([f(D[k]) for k in ['dA_dCg_total', 'dA_dB', 'dA_dW']], axis=1)
        res = S.T @ weights - [1, 0, 0]
        np.testing.assert_allclose(res, 0, atol=1e-8)
        rms = np.sqrt(sum((x * x * y * y for x, y in zip(weights, sigma))))
        same(rms, rec['glucose_noise_mmol_L'])
        ans.append([col, *wave, *weights, *sigma, rms, *res])
    save('multichannel', pd.DataFrame(ans, columns='ring nm1 nm2 nm3 w1 w2 w3 u1 u2 u3 rms residual_G residual_B residual_W'.split()))
    print('multichannel', np.array(ans, dtype=object)[:, [0, 10, 11, 12, 13]])
    q = r['restricted']
    print('short wavelength winners', sum(r['full'].wavelength_nm < 1000))
    print(q.query('wavelength_nm==1050 and SDS_mm==0.5').groupby('B').size())
    print(q.query('case=="D" and K==.0001 and ((W==0 and B==0) or (W==.01 and B==.001))'))
    print('full', r['full'].query('case=="D" and K==.0001 and ((W==0 and B==0) or (W==.01 and B==.001))'))
    print('counts by blood', pd.crosstab(q.B, q.wavelength_nm))
    parts = []
    for c in cfg.n_cases:
        d = met.load_case_metrics(c, scattering_model=scattering_model)
        w = d['power_dB'].index
        paths = d['mean_path_derm']
        # Separate the two terms and check against the framework total.
        B1 = paths.mul((0.39 * exp.Bosschaart_2014_interp_oxy_ser + 0.61 * exp.Bosschaart_2014_interp_deoxy_ser - t.baseline_derm).loc[w], axis=0)
        B2 = d['derm_dA_dmu_s'].mul(met.blood_scattering_derivative(scattering_model).loc[w], axis=0)
        same(B1 + B2, d['dA_dB'])
        W = sum((d['mean_path_' + l].mul((exp.Fewell_2019_interp_ser - v).loc[w], axis=0) for l, v in [('epi', t.baseline_epi), ('derm', t.baseline_derm), ('sub', t.baseline_zero)]))
        same(W, d['dA_dW'])
        for a, b in [(1050, 0.8), (1100, 0.5), (1020, 1.7), (1050, 0.5), (1100, 1.4), (1110, 1.4), (1370, 4.1)]:
            k = 'SDS_' + str(b) + 'mm'
            parts.append([c, a, b, *[v.loc[a, k] for v in [d['dA_dCg_total'], B1, B2, d['dA_dB'], W, d['power_dB']]]])
    save('components', pd.DataFrame(parts, columns='case nm sds G Babs Bscat B W dB'.split()))


if __name__ == '__main__':
    run(output_folder())
