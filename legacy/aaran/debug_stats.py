import scanpy as sc, pandas as pd, numpy as np
import sys

try:
    a = sc.read_h5ad('/home/yzy21/yy/aaran/dt/gene_expression_annotated.h5ad')
    def get_stats(g):
        X = a[:, g].layers['lognorm']
        if hasattr(X, 'toarray'): X = X.toarray()
        X = np.asarray(X).flatten()
        gm = X.mean()
        df = pd.DataFrame({'expr': X, 'type': a.obs['cell_type'].values})
        m = df.groupby('type')['expr'].mean()
        f = (df['expr'] > 0).groupby(df['type']).mean()
        return gm, m, f

    for gene in ['PTPRC', 'CD4']:
        gm, m, f = get_stats(gene)
        print(f'\n--- {gene} ---')
        print(f'Global Mean: {gm:.4f}')
        res = pd.DataFrame({'mean': m, 'frac_pos': f})
        res['is_pos_2x'] = (res['frac_pos'] >= 0.10) & (res['mean'] >= max(0.25, 2.0*gm))
        res['is_pos_1.5x'] = (res['frac_pos'] >= 0.10) & (res['mean'] >= max(0.25, 1.5*gm))
        print(res.sort_values('mean', ascending=False))
except Exception as e:
    print(e)
    sys.exit(1)
