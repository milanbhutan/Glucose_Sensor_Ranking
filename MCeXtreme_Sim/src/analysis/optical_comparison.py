"""Optical properties and single-return geometry, Sections III and IV."""
from tissue_model import tissue_params as t, glucose_effects as gluc
import pandas as pd
from analysis.paper_metrics import output_folder



def run(o):
    print('deep indices', t.derm_n_sim, t.sub_n_sim)
    print('slopes', gluc.dmu_a_dCg.loc[[660, 940, 999, 1000, 1020, 1030, 1110, 1314, 1450]].to_dict())
    for layer in ['epi', 'derm', 'sub']:
        a = getattr(t, layer + '_mu_a_sim')
        s = getattr(t, layer + '_mu_s_red_sim')
        print(layer, 'peaks', [(z.loc[1400:1500].idxmax(), z.loc[1400:1500].max()) for z in [a, s]], 'mu_a 1030/1450', a[1030], a[1450])
    from paths import MCX_DIR
    from model_validation import tissue_params_Ge_2024 as ge
    import numpy as np
    print('Case B transmission bound in degrees', np.degrees(np.arcsin(1.37 / 1.4)))
    optics = []
    for source in ['shimojo_dermis_absorption', 'jonasson_lower_dermis_absorption']:
        f = MCX_DIR / 'Exp_Absorption' / (source + '.csv')
        val = pd.read_csv(f, comment='#', index_col=0).loc[800].item()
        optics.append([source, 'dermis', 800, val])
    for layer in ['epi', 'derm', 'sub']:
        for nm in [760, 800, 930, 970, 1030, 1200, 1450]:
            optics.append(['constituent', layer, nm, getattr(t, layer + '_mu_a_sim')[nm]])
    optics.append(['Iino', 'derm', 1450, ge.derm_mu_a_sim[1450]])
    pd.DataFrame(optics, columns=['source', 'layer', 'nm', 'absorption_per_mm']).to_csv(o / 'optical_comparison.csv', index=False)
    print('One-way attenuation factor for one extra dermal mm at 1450 nm', np.exp(-ge.derm_mu_a_sim[1450]))
    print('Limiting single-return glass path in mm', 0.2 + 0.2 / np.sqrt(1 - (1.37 / 1.4) ** 2))


if __name__ == '__main__':
    run(output_folder())
