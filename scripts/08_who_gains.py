"""
08. Who gains from planning new schools and new sidewalk together

This script asks whether the children reached by the plans of script 07 are concentrated among more or
less marginalised neighbourhoods, and whether the joint plan reaches more marginalised children than the
union of separate plans.

How to run
    python 08_who_gains.py
    python 08_who_gains.py --only metro_zacatecas_guadalupe
    python 08_who_gains.py --root "D:/another/folder"

Requirements: the packages of requirements.txt. No solver is needed. common.py must be in the same
folder.

Inputs, under ROOT
    Results/tables/07_<metro>_block_gains.parquet: for every grid plan of script 07 (joint, and union of
        separate plans), the share of the children of each block not covered at baseline that the plan
        covers.
    Results/tables/07_<metro>_grid.parquet: value, gap and gain of planning together of every grid plan.
    Data/instances/<metro>_T15_blocks.parquet: blocks not covered at baseline, with children aged 6 to 11.
    Data/access/<metro>_block_access.parquet: block network node, AGEB, urban marginalisation index and
        degree (CONAPO, 2020).
    Data/access/<metro>_edge_times.parquet: the walking network, used to measure how close AGEBs are to
        each other.

Outputs, under ROOT
    Results/tables/08_<metro>_concentration.parquet and 08_<metro>_degree.parquet.
    Results/tables/08_<metro>_ageb_groups.parquet: neighbourhood group of each AGEB.
    Results/reports/report_08_who_gains_<timestamp>.md: report of all metros.

Units and ranking
    The unit is the block not covered at baseline, weighted by its children aged 6 to 11. Blocks are
    ranked by the urban marginalisation index of their AGEB (CONAPO, 2020), from the most marginalised
    (lowest index) to the least marginalised. Blocks whose AGEB has no index are left out and counted
    in the report.

Concentration of gains
    For a plan, y_i is the share of the children of block i that the plan brings within the limit, a
    number between 0 and 1. The concentration index of Erreygers (2009) for a bounded variable is
    E = 8 cov_w(y, R), with R the fractional rank of the block in the children-weighted ranking (blocks
    with the same index share the mean rank of their group) and cov_w the children-weighted covariance.
    E is negative when gains are concentrated among more marginalised children and positive when they
    are concentrated among less marginalised children. The difference E_joint - E_union tells whether
    planning together moves gains toward (negative) or away from (positive) more marginalised children.

Inference
    Blocks in the same neighbourhood share streets, schools and the marginalisation index of their AGEB,
    so they are not independent. Intervals come from a cluster bootstrap with 999 replicates and two
    definitions of cluster: the AGEB, and neighbourhood groups of about ten AGEBs. The groups are built
    by average-linkage clustering of the AGEBs that contain blocks of the analysis, on walking time
    between their most populous blocks, with the group size of notebook 04. Each replicate resamples
    clusters with replacement; E for the joint plan, E for the union and their difference are computed
    on the same replicate, so the interval of the difference is paired. The p-value of the difference is
    twice the share of replicates on the other side of zero (percentile bootstrap). One random
    generator, seeded with SEED, serves all metros in the order given, so a run with --only draws
    different replicates for a metro than a run of all four.

Gains by degree
    Children gained by the joint plan and by the union in each marginalisation degree at the three
    budget points of script 07, with the share of the children of the degree that each plan reaches and
    AGEB-cluster bootstrap intervals of the difference.
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import squareform

from common import ROOT, METROS, log_line, md_table

# ---------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------
ALL_METROS = list(METROS)
ONLY = list(ALL_METROS)
LIMIT = 15                                   # minutes, the limit of the plans analysed
BUDGET_POINTS = [(2, 5), (5, 20), (10, 50)]  # (schools, kilometres) of the gains by degree
N_BOOT = 999
AGEBS_PER_GROUP = 10                         # AGEBs per neighbourhood group, as in notebook 04
SEED = 20260
GM_ORDER = ['Muy alto', 'Alto', 'Medio', 'Bajo', 'Muy bajo']


def set_paths(root):
    global ROOT, ACCESS_DIR, INSTANCE_DIR, TABLE_DIR, REPORT_DIR
    ROOT = root
    ACCESS_DIR = os.path.join(ROOT, 'Data', 'access')
    INSTANCE_DIR = os.path.join(ROOT, 'Data', 'instances')
    TABLE_DIR = os.path.join(ROOT, 'Results', 'tables')
    REPORT_DIR = os.path.join(ROOT, 'Results', 'reports')


set_paths(ROOT)


def log(msg):
    log_line(msg)


# ---------------------------------------------------------------------------------------------------
# Walking network
# ---------------------------------------------------------------------------------------------------
def network(E, extra_nodes):
    # Graph of all streets, both directions, with the mean of the two walking times of each edge.
    ids = pd.Index(pd.unique(np.concatenate([E['u'].values, E['v'].values, extra_nodes])))
    u, v = ids.get_indexer(E['u']), ids.get_indexer(E['v'])
    w = (E['minutes_u_to_v'].values + E['minutes_v_to_u'].values) / 2.0
    keep = u != v
    a = np.concatenate([u[keep], v[keep]])
    b = np.concatenate([v[keep], u[keep]])
    ww = np.maximum(np.concatenate([w[keep], w[keep]]), 1e-9)
    arcs = pd.DataFrame({'a': a, 'b': b, 'w': ww}).sort_values('w').drop_duplicates(['a', 'b'])
    G = csr_matrix((arcs['w'].values, (arcs['a'].values, arcs['b'].values)), shape=(len(ids), len(ids)))
    return G, ids


def ageb_groups(G, ids, BA, size):
    # Neighbourhood groups of about `size` AGEBs: average-linkage clustering on walking time between
    # the nodes of the most populous block of each AGEB. Pairs not connected get the largest finite
    # time in the matrix plus one hour.
    rep = BA.sort_values('POBTOT', ascending=False).drop_duplicates('AGEB_KEY')
    nodes = ids.get_indexer(rep['node'].values)
    D = dijkstra(G, directed=True, indices=nodes)[:, nodes]
    D = np.minimum(D, D.T)
    finite = np.isfinite(D)
    D[~finite] = (D[finite].max() if finite.any() else 0.0) + 60.0
    np.fill_diagonal(D, 0.0)
    n = len(rep)
    n_groups = max(1, int(round(n / size)))
    if n < 3:
        lab = np.ones(n, dtype=int)
    else:
        Z = linkage(squareform(D, checks=False), method='average')
        lab = fcluster(Z, t=n_groups, criterion='maxclust')
    return pd.DataFrame({'AGEB_KEY': rep['AGEB_KEY'].values, 'group': lab})


# ---------------------------------------------------------------------------------------------------
# Concentration index and bootstrap
# ---------------------------------------------------------------------------------------------------
def erreygers(Y, w, tie_start, tie_len):
    # E = 8 cov_w(y, R) for every column of Y (blocks sorted by the ranking variable). Blocks with the
    # same value of the ranking variable form contiguous groups that share the mean fractional rank.
    W = w.sum()
    if W <= 0:
        return np.full(Y.shape[1], np.nan)
    gw = np.add.reduceat(w, tie_start)
    cum = np.cumsum(gw) - gw
    R = np.repeat((cum + gw / 2.0) / W, tie_len)
    mu_y = (w[:, None] * Y).sum(0) / W
    mu_r = (w * R).sum() / W
    return 8.0 * ((w * (R - mu_r))[:, None] * (Y - mu_y)).sum(0) / W


def cluster_draws(cluster_codes, n_boot, rng):
    # Multiplicity of every block in each replicate of a cluster bootstrap.
    n_c = cluster_codes.max() + 1
    counts = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_boot)   # replicates x clusters
    return counts[:, cluster_codes].astype(np.int32)                      # replicates x blocks


def boot_summary(est, reps):
    # Percentile interval and two-sided bootstrap p-value; no p-value when every replicate is zero
    # (the two plans compared cover the same children in the same blocks).
    lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    share_ge = np.nanmean(reps >= 0, axis=0)
    share_le = np.nanmean(reps <= 0, axis=0)
    p = np.minimum(1.0, 2.0 * np.minimum(share_ge, share_le))
    p = np.where(np.all(np.abs(reps) < 1e-12, axis=0) & (np.abs(est) < 1e-12), np.nan, p)
    return lo, hi, p


# ---------------------------------------------------------------------------------------------------
# One metro
# ---------------------------------------------------------------------------------------------------
def run_metro(metro, rng):
    t0 = time.time()
    BA = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_block_access.parquet'))
    E = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_edge_times.parquet'))
    ub = pd.read_parquet(os.path.join(INSTANCE_DIR, f'{metro}_T{LIMIT}_blocks.parquet'))
    BG = pd.read_parquet(os.path.join(TABLE_DIR, f'07_{metro}_block_gains.parquet'))
    GR = pd.read_parquet(os.path.join(TABLE_DIR, f'07_{metro}_grid.parquet'))

    # analysis blocks
    blk = ub[['CVEGEO', 'children']].merge(
        BA[['CVEGEO', 'AGEB_KEY', 'IM_2020', 'GM_2020', 'node']], on='CVEGEO', how='left')
    blk = blk[blk['children'] > 0]
    no_index = blk['IM_2020'].isna()
    dropped = {'blocks': int(no_index.sum()), 'children': float(blk.loc[no_index, 'children'].sum())}
    blk = blk[~no_index].sort_values(['IM_2020', 'CVEGEO']).reset_index(drop=True)
    n = len(blk)
    w = blk['children'].values.astype(float)
    im = blk['IM_2020'].values
    tie_start = np.r_[0, np.nonzero(np.diff(im) != 0)[0] + 1]
    tie_len = np.diff(np.r_[tie_start, n])
    log(f'{metro}: {n} blocks, {w.sum():.0f} children; {dropped["blocks"]} blocks without index left out')

    # plans
    pairs = GR[(GR['p'] > 0) & (GR['L'] > 0)].sort_values(['p', 'L'])
    keys = list(zip(pairs['p'].values, pairs['L'].values))
    share = BG.pivot_table(index='CVEGEO', columns=['plan', 'p', 'L'], values='share_gained', aggfunc='first')
    YJ = np.column_stack([share[('joint', p, L)].reindex(blk['CVEGEO']).fillna(0.0).values for p, L in keys])
    YU = np.column_stack([share[('union of separate plans', p, L)].reindex(blk['CVEGEO']).fillna(0.0).values for p, L in keys])

    # network and neighbourhood groups
    G, ids = network(E, BA['node'].values)
    grp = ageb_groups(G, ids, BA[BA['AGEB_KEY'].isin(blk['AGEB_KEY'].unique())], AGEBS_PER_GROUP)
    grp.to_parquet(os.path.join(TABLE_DIR, f'08_{metro}_ageb_groups.parquet'), index=False)
    ageb_code = pd.factorize(blk['AGEB_KEY'])[0]
    group_code = pd.factorize(blk['AGEB_KEY'].map(grp.set_index('AGEB_KEY')['group']).fillna(-1))[0]

    # concentration indices
    eJ, eU = erreygers(YJ, w, tie_start, tie_len), erreygers(YU, w, tie_start, tie_len)
    out = pairs[['p', 'L', 'joint', 'union', 'planning_together_C', 'gap_pct']].reset_index(drop=True).copy()
    out.insert(0, 'metro', metro)
    out['E_joint'], out['E_union'], out['E_diff'] = eJ, eU, eJ - eU
    for name, codes in [('ageb', ageb_code), ('group', group_code)]:
        M = cluster_draws(codes, N_BOOT, rng)
        RJ = np.empty((N_BOOT, len(keys)))
        RU = np.empty((N_BOOT, len(keys)))
        for b in range(N_BOOT):
            wb = w * M[b]
            RJ[b], RU[b] = erreygers(YJ, wb, tie_start, tie_len), erreygers(YU, wb, tie_start, tie_len)
        for lab, est, reps in [('joint', eJ, RJ), ('union', eU, RU), ('diff', eJ - eU, RJ - RU)]:
            lo, hi, p = boot_summary(est, reps)
            out[f'E_{lab}_lo_{name}'], out[f'E_{lab}_hi_{name}'] = lo, hi
            if lab == 'diff':
                out[f'p_diff_{name}'] = p
    out['clusters_ageb'], out['clusters_group'] = ageb_code.max() + 1, group_code.max() + 1
    log(f'{metro}: concentration indices done, {round((time.time() - t0) / 60, 1)} min')

    # gains by degree at the budget points, AGEB-cluster bootstrap of the difference
    deg_rows = []
    M = cluster_draws(ageb_code, N_BOOT, rng)
    gm = blk['GM_2020'].values
    for p, L in BUDGET_POINTS:
        if (p, L) not in keys:
            continue
        j = keys.index((p, L))
        for g in GM_ORDER:
            m = gm == g
            if not m.any():
                continue
            cj, cu, tot = (w[m] * YJ[m, j]).sum(), (w[m] * YU[m, j]).sum(), w[m].sum()
            reps = (M[:, m] * (w[m] * (YJ[m, j] - YU[m, j]))[None, :]).sum(1)
            lo, hi = np.percentile(reps, [2.5, 97.5])
            deg_rows.append({'metro': metro, 'p': p, 'L': L, 'degree': g, 'children_not_covered': round(tot, 1),
                             'gained_joint': round(cj, 1), 'gained_union': round(cu, 1),
                             'pct_of_degree_joint': round(100 * cj / tot, 2), 'pct_of_degree_union': round(100 * cu / tot, 2),
                             'diff_children': round(cj - cu, 1), 'diff_lo': round(lo, 1), 'diff_hi': round(hi, 1)})
    deg = pd.DataFrame(deg_rows)

    out.to_parquet(os.path.join(TABLE_DIR, f'08_{metro}_concentration.parquet'), index=False)
    deg.to_parquet(os.path.join(TABLE_DIR, f'08_{metro}_degree.parquet'), index=False)
    info = {'metro': metro, 'blocks': n, 'children': round(w.sum(), 1),
            'blocks_without_index': dropped['blocks'], 'children_without_index': round(dropped['children'], 1),
            'agebs': int(ageb_code.max() + 1), 'neighbourhood_groups': int(group_code.max() + 1),
            'minutes': round((time.time() - t0) / 60, 1)}
    return info, out, deg


# ---------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------
def rounded(df, digits=4):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == 'f':
            df[c] = df[c].round(digits)
    return df


def write_report(infos, outs, degs, path):
    lines = ['# 08 Who gains from planning new schools and new sidewalk together', '',
             f'written (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}', '',
             '## Settings', '',
             f'- metros: {[i["metro"] for i in infos]}',
             f'- limit {LIMIT} minutes; budget points {BUDGET_POINTS}',
             f'- bootstrap replicates {N_BOOT}; about {AGEBS_PER_GROUP} AGEBs per neighbourhood group; seed {SEED}',
             f'- Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}', '',
             '## Data', '', md_table(pd.DataFrame(infos)), '',
             '## Concentration of gains', '',
             'Erreygers index E = 8 cov_w(y, R) of the share of children gained, blocks ranked from the most to the least marginalised '
             '(negative E: gains concentrated among more marginalised children). E_diff = E_joint - E_union. Intervals are 95 per cent '
             'percentile intervals of a cluster bootstrap by AGEB (_ageb) and by neighbourhood group (_group); p_diff is the two-sided '
             'bootstrap p-value of E_diff. gap_pct is the gap of the joint solve in script 07.', '',
             md_table(rounded(pd.concat(outs, ignore_index=True))), '',
             '## Gains by marginalisation degree', '',
             'Children gained by the joint plan and by the union in each degree at the budget points, with a 95 per cent AGEB-cluster '
             'bootstrap interval of the difference.', '',
             md_table(pd.concat(degs, ignore_index=True)), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Who gains from the plans of script 07.')
    ap.add_argument('--root', default=ROOT, help='folder that holds Data and Results')
    ap.add_argument('--only', nargs='+', default=ONLY, help='metros to process, in order')
    args = ap.parse_args(argv)
    set_paths(args.root)
    os.makedirs(REPORT_DIR, exist_ok=True)
    need = []
    for m in args.only:
        need += [os.path.join(TABLE_DIR, f'07_{m}_block_gains.parquet'), os.path.join(TABLE_DIR, f'07_{m}_grid.parquet'),
                 os.path.join(INSTANCE_DIR, f'{m}_T{LIMIT}_blocks.parquet'),
                 os.path.join(ACCESS_DIR, f'{m}_block_access.parquet'), os.path.join(ACCESS_DIR, f'{m}_edge_times.parquet')]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        for p in missing:
            log(f'missing input: {p}')
        return 1
    rng = np.random.default_rng(SEED)
    res = [run_metro(m, rng) for m in args.only]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')
    path = os.path.join(REPORT_DIR, f'report_08_who_gains_{stamp}.md')
    write_report(*[list(x) for x in zip(*res)], path)
    log(f'report: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
