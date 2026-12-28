"""Sections IV-B through IV-D. Verify saved batches, convergence and Ge comparisons."""
import hashlib
import numpy as np
import pandas as pd
from paths import hardware_DIR, validation_DIR, MCX_DIR
from photon_sim import sim_config as cfg
from model_validation import tissue_params_Ge_2024 as g
from tissue_model import tissue_params as t, glucose_effects as gluc
from analysis.paper_metrics import output_folder



def run(o):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')

    def save(name, x):
        pd.DataFrame(x).to_csv(o / (name + '.csv'), index=False)

    def same(a, b):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True)
    ref = pd.read_csv(validation_DIR / 'ge2024_fig5_sds29.csv', index_col=0)
    print('1314 approx Fig 5e', np.interp(1314, ref.index, ref.dA_dCg_total))
    deltas = []
    records = []
    conv = []
    reference = []
    summary = []
    hashes = []
    pivot = {}
    wls = sorted(list(range(1000, 1701, 10)) + [1314])
    for model, folder in [('Ge', validation_DIR / 'refractive_index_results_Ge'), ('constituent', hardware_DIR / 'sensor_results_refractive_index'), ('conv', validation_DIR / 'convergence_results')]:
        for p in sorted(folder.glob('*')):
            if not p.is_dir():
                continue
            if model == 'conv':
                name = int(p.name.split('_')[-1])
                cols = list(cfg.sds_mm)[4:9]
            else:
                name = next((k for k, q in cfg.n_cases.items() if p.name == 'epi_n_%.3f_background_n_%.1f' % (q['epi_n'], q['background_n'])))
                cols = list(cfg.sds_mm)
            ix = list(range(600, 1701, 10)) if model == 'constituent' else wls
            m = cfg.metric_names
            assert len(list((p / 'checkpoints').glob('*.npz'))) == 5 * len(ix)
            a = np.empty((5, len(ix), len(m), len(cols)))
            for b in range(5):
                for i, nm in enumerate(ix):
                    f = p / 'checkpoints' / f'batch_{b}_wl_{nm}.npz'
                    with np.load(f, allow_pickle=False) as q:
                        assert set(q.files) == set(m) and len(q.files) == 18
                        if any((q[k].shape != (len(cols),) for k in m)):
                            raise ValueError(f'Unexpected ring count in {f}')
                        a[b, i] = np.stack([q[k] for k in m])
                    hashes.append([f.relative_to(MCX_DIR).as_posix(), hashlib.sha256(f.read_bytes()).hexdigest()])
            if model != 'conv':
                assert np.isfinite(a).all()
            with np.errstate(invalid='ignore'):
                mean = a.mean(0)
                se = a.std(axis=0, ddof=1) / np.sqrt(5)
                for typ, x in [('Mean', mean), ('Error', se)]:
                    for j, k in enumerate(m):
                        file = p / (typ.lower() + '_metrics') / f'Metric_{typ}_{k}.csv'
                        v = pd.read_csv(file, index_col=0)
                        assert list(v.index) == ix and list(v.columns) == cols
                        same(v.values, x[:, j])
                        records.append([model, name, typ, k, 5 * len(ix), np.nanmax(abs(v.values - x[:, j])), (~np.isfinite(v.values)).sum()])
                D = {k: a[:, :, j, :] for j, k in enumerate(m)}
                deep = D['mean_path_derm'] + D['mean_path_sub']
                same(D['dA_dmu_a'], deep)
                same(D['dA_dmu_s'], D['derm_dA_dmu_s'] + D['sub_dA_dmu_s'])
                same(D['dA_dCg_mu_a'], deep * gluc.dmu_a_dCg.loc[ix].to_numpy()[:, None])
                tissue = t if model == 'constituent' else g
                scat = sum((D[l + '_dA_dmu_s'] * getattr(tissue, l + '_mu_s_sim').loc[ix].to_numpy()[:, None] for l in ['derm', 'sub']))
                same(D['dA_dCg_mu_s'], -0.0029 * scat)
                same(D['dA_dCg_total'], D['dA_dCg_mu_s'] + D['dA_dCg_mu_a'])
                same(D['mean_path_total'], sum((D['mean_path_' + l] for l in ['glass', 'epi', 'derm', 'sub'])))
                for l in ['glass', 'epi', 'derm', 'sub']:
                    same(D['beta_' + l], D['mean_path_' + l] / D['mean_path_total'])
            j = cols.index('SDS_2.9mm')
            v = mean[:, m.index('dA_dCg_total'), j]
            u = se[:, m.index('dA_dCg_total'), j]
            valid = np.isfinite(u) & np.isfinite(v)
            if model == 'conv':
                pivot[name] = v
                conv.append([name, valid.sum(), np.median(u[valid]), np.percentile(u[valid], 90)])
            else:
                for nm in [1314, 1450]:
                    if nm not in ix:
                        continue
                    i = ix.index(nm)
                    summary.append([model, name, nm, v[i], u[i], mean[i, m.index('mean_path_glass'), j], mean[i, m.index('dA_dmu_s'), j]])
                if model == 'Ge':
                    for k in ['dA_dmu_a', 'dA_dmu_s', 'dA_dCg_total']:
                        y = mean[:, m.index(k), j]
                        reference.append([name, k, len(ref), np.mean((np.interp(ref.index, ix, y) - ref[k].values) ** 2) ** 0.5, y[ix.index(1314)], np.interp(1314, ref.index, ref[k])])
                    delta = D['dA_dCg_total'][:, ix.index(1314), cols.index('SDS_2.0mm')] - D['dA_dCg_total'][:, ix.index(1314), cols.index('SDS_1.7mm')]
                    deltas.append([name, *delta, delta.mean(), delta.std(ddof=1) / np.sqrt(5)])
                    print('1314 diff', name, delta.mean(), delta.std(ddof=1) / np.sqrt(5))
            print(model, name, 'verified', flush=True)
    save('checkpoint_hashes', pd.DataFrame(hashes, columns=['file', 'sha256']))
    assert len(hashes) == 7095 and len(records) == 612
    save('verification', pd.DataFrame(records, columns='model case_or_N type metric NPZ_in_series max_diff nonfinite'.split()))
    save('benchmark', pd.DataFrame(reference, columns='case metric n RMSE at1314 interpolated_reference'.split()))
    save('spectral_checks', pd.DataFrame(summary, columns='model case nm G SE glass Js'.split()))
    df = pd.DataFrame(conv, columns='N finite median p90'.split()).sort_values('N')
    df['rms_vs_1e8'] = [np.nanmean((pivot[n] - pivot[10 ** 8]) ** 2) ** 0.5 for n in df.N]
    save('convergence', df)
    print(df.to_string(index=False))
    x = df.query('N>=1000')
    print('slope', np.polyfit(np.log(x.N), np.log(x['median']), 1)[0])
    gap = ref.dA_dCg_total - ref.dA_dCg_mu_a - ref.dA_dCg_mu_s
    gap.to_csv(o / 'ge_closure.csv', header=['total_minus_abs_and_scat_L_per_mmol'])
    print('Max abs. digitization gap', gap.abs().max(), 'at', gap.abs().idxmax(), 'nm')
    keys = ['mean_path_glass', 'dA_dmu_a', 'dA_dmu_s', 'dA_dCg_mu_a', 'dA_dCg_mu_s', 'dA_dCg_total', 'power_dB']
    rows = {}
    for case, settings in zip('ABCDE', ['1.370_background_n_1.0', '1.370_background_n_1.4', '1.466_background_n_1.0', '1.466_background_n_1.4', '1.400_background_n_1.4']):
        folder = validation_DIR / 'refractive_index_results_Ge' / ('epi_n_' + settings) / 'mean_metrics'
        rows[case] = {k: pd.read_csv(folder / ('Metric_Mean_' + k + '.csv'), index_col=0).loc[1450, 'SDS_2.9mm'] for k in keys}
    df = pd.DataFrame.from_dict(rows, orient='index')
    print(df.to_string())
    df.to_csv(o / 'at1450_ge.csv', index_label='case')
    save('differential_1314', pd.DataFrame(deltas, columns='case batch0 batch1 batch2 batch3 batch4 mean SE'.split()))


if __name__ == '__main__':
    run(output_folder())
