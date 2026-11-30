"""
09. Robustness of the plans to errors in the sidewalk audit

The plans of script 07 rest on the sidewalk status that notebook 03 transfers from the INEGI street
audit to the network. This script asks how many children the plans still bring within the walking
limit when that status is wrong as often as the comparison with OpenStreetMap in notebook 05 suggests,
and whether planning schools and sidewalk together still beats the union of separate plans.

How to run
    python 09_audit_robustness.py
    python 09_audit_robustness.py --only metro_zacatecas_guadalupe
    python 09_audit_robustness.py --root "D:/another/folder"

Requirements: the packages of requirements.txt. No solver licence is needed. common.py must be in the
same folder.

Inputs, under ROOT
    Data/validation/audit_osm_disagreement.parquet: edges compared with the OpenStreetMap sidewalk tag
        and edges in disagreement, by street-class group and audit status (notebook 05).
    Data/access/<metro>_edge_times.parquet, <metro>_block_access.parquet, <metro>_facilities.parquet:
        network with sidewalk status, blocks and existing schools (notebook 04).
    Data/instances/<metro>_T15_blocks.parquet and <metro>_T15_gap_edges.parquet: blocks not covered
        at baseline and the edges of each gap (notebook 06).
    Results/plans/07_<metro>_plans.parquet and Results/tables/07_<metro>_checks.parquet: plans and
        their coverage re-timed on the network (script 07).

Outputs, under ROOT
    Results/checkpoints/09/<metro>_<unit>/s<scenario>.pkl: one file per scenario. A run that stops
        starts again where it stopped.
    Results/tables/09_<metro>_scenarios.parquet: every scenario, with the children gained by each plan.
    Results/tables/09_<metro>_summary.parquet: summary over scenarios by error unit and budget point.
    Results/reports/report_09_audit_robustness_<timestamp>.md and 09_log.txt.

Error model
    Notebook 05 compares the audit status of street edges with the OpenStreetMap sidewalk tag. For an
    edge that the audit records with a sidewalk, a disagreement is an edge tagged without one, and the
    reverse for an edge recorded without a sidewalk. The rates are pooled over the four metros because
    some cells hold few edges, and they are kept by street-class group (arterial, collector, local,
    unclassified) and audit status, the two factors along which they differ most. The disagreement
    rate is used as the rate of error of the audit. It is an upper reference: some disagreements are
    errors of OpenStreetMap, and the audit (2020) is older than the OpenStreetMap data (2026), so a
    sidewalk built in between counts as a disagreement.

    Each scenario first draws the rate of every cell from its Jeffreys posterior, Beta(k + 1/2,
    n - k + 1/2), with k edges in disagreement out of n, so that cells with few edges carry their
    uncertainty, and then switches the status of each unit of street with the drawn rate of its cell.
    Only street edges whose status came from the audit change; streets that were not audited, paths,
    footways and the links between detached parts keep their status. Two units are used. In the main
    case a unit is a street segment between intersections: edges joined at nodes where only the two of
    them meet, with the same street-class group and the same status, switch together, because the audit
    records a block face between corners and its errors run along it. In the second case every edge
    switches on its own, which spreads the same expected length of errors over more places.

    N_SCENARIOS = 100 scenarios per unit give a Monte Carlo standard error of at most 5 percentage
    points for any share of scenarios, and below 1 per cent of the mean for the gains reported.

Evaluation
    In each scenario, the coverage of the network with its switched status is computed for the
    baseline (existing schools, no new sidewalk) and for each plan of script 07 at the budget points:
    the joint plan and the union of the schools-alone and sidewalk-alone plans. A plan keeps the network
    nodes of its new schools and the edges of its built gaps, which have a sidewalk whatever the
    scenario says. Coverage follows script 07: the single path with the smallest average of the walk
    there and back, on edges with a sidewalk and edges not audited, within 15 minutes including both
    straight connectors; existing schools take any number of children and a new school at most 276,
    assigned by a linear programme. The gain of a plan in a scenario is its coverage minus the baseline
    coverage of the same scenario, so a block that the switched status leaves within reach of an
    existing school is not counted as a gain. C = gain of the joint plan minus gain of the union.

    The plans are those chosen on the recorded status. They are not chosen again in each scenario:
    the question is what the plans a city would build from the audit deliver if the audit is wrong.

    With no switched edge the evaluation reproduces the re-timed coverage of script 07; the report
    gives both numbers as a check.

Summary
    For each metro, unit and budget point: the gain of each plan with the recorded status, the mean and
    the 5th, 50th and 95th percentiles over scenarios, the mean gain as a share of the recorded gain,
    the share of scenarios with C > 0 and with C >= 0 (Wilson 95 per cent intervals), and the mean
    kilometres of built sidewalk on edges that already have one in the scenario.
"""
import argparse
import os
import pickle
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.stats import beta

from common import ROOT, METROS, log_line, md_table, save_atomic, keep_awake

# ---------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------
ALL_METROS = list(METROS)
ONLY = list(ALL_METROS)
LIMIT = 15                                   # minutes
CAPACITY = 276                               # children per new school, as in script 07
CANDIDATES = 'two_per_ageb'                  # candidate sites of the main model of script 07
BUDGET_POINTS = [(2, 5), (5, 20), (10, 50)]  # (schools, kilometres), as in scripts 07 and 08
UNITS = ['segment', 'edge']                  # unit of error; the first is the main case
N_SCENARIOS = 100
FLAT_KMH = 4.8
SEED = 20261
CLASS_GROUP = {'residential': 'local', 'living_street': 'local', 'unclassified': 'unclassified',
               'tertiary': 'collector', 'tertiary_link': 'collector',
               'secondary': 'arterial', 'secondary_link': 'arterial', 'primary': 'arterial',
               'primary_link': 'arterial', 'trunk': 'arterial', 'trunk_link': 'arterial'}
STATUS_AUDITED = ['sidewalk', 'no sidewalk']


def set_paths(root):
    global ROOT, ACCESS_DIR, INSTANCE_DIR, VALID_DIR, PLAN_DIR, TABLE_DIR, REPORT_DIR, CHECK_DIR, LOG_PATH
    ROOT = root
    ACCESS_DIR = os.path.join(ROOT, 'Data', 'access')
    INSTANCE_DIR = os.path.join(ROOT, 'Data', 'instances')
    VALID_DIR = os.path.join(ROOT, 'Data', 'validation')
    PLAN_DIR = os.path.join(ROOT, 'Results', 'plans')
    TABLE_DIR = os.path.join(ROOT, 'Results', 'tables')
    REPORT_DIR = os.path.join(ROOT, 'Results', 'reports')
    CHECK_DIR = os.path.join(ROOT, 'Results', 'checkpoints', '09')
    LOG_PATH = os.path.join(REPORT_DIR, '09_log.txt')


set_paths(ROOT)


def log(msg):
    log_line(msg, LOG_PATH)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * p, 1), round(100 * (c - h), 1), round(100 * (c + h), 1)


# ---------------------------------------------------------------------------------------------------
# Error rates
# ---------------------------------------------------------------------------------------------------
def read_rates():
    r = pd.read_parquet(os.path.join(VALID_DIR, 'audit_osm_disagreement.parquet'))
    r = r[r['group'].isin(set(CLASS_GROUP.values())) & r['audit'].isin(STATUS_AUDITED)].copy()
    r['a'] = r['edges_disagree'] + 0.5
    r['b'] = r['edges'] - r['edges_disagree'] + 0.5
    r['jeffreys_mean_pct'] = (100 * r['a'] / (r['a'] + r['b'])).round(1)
    r['jeffreys_lo_pct'] = (100 * beta.ppf(0.025, r['a'], r['b'])).round(1)
    r['jeffreys_hi_pct'] = (100 * beta.ppf(0.975, r['a'], r['b'])).round(1)
    return r.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------
# Network and coverage
# ---------------------------------------------------------------------------------------------------
class Network:
    # Network of one metro with blocks and existing schools, and coverage for a sidewalk status and a
    # set of new schools.

    def __init__(self, metro):
        E = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_edge_times.parquet'))
        B = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_block_access.parquet'))
        F = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_facilities.parquet'))
        self.E = E.reset_index(drop=True)
        ids = pd.Index(pd.unique(np.concatenate([E['u'].values, E['v'].values, B['node'].values, F['node'].values])))
        self.ids = ids
        self.n = len(ids) + 1                 # the last node is a source joined to every existing school
        self.src = len(ids)
        self.u = ids.get_indexer(E['u'].values)
        self.v = ids.get_indexer(E['v'].values)
        self.w = (E['minutes_u_to_v'].values + E['minutes_v_to_u'].values) / 2.0
        self.no_sw = E['no_sidewalk_broad'].values.astype(bool)
        snap = F.groupby('node')['snap_m'].min()
        self.f_node = ids.get_indexer(snap.index)
        self.f_conn = snap.values / 1000.0 / FLAT_KMH * 60.0
        B = B[B['node'].notna()].copy()
        self.cvegeo = B['CVEGEO'].astype(str).values
        self.bnode = ids.get_indexer(B['node'].values)
        self.bconn = B['connector_m'].values / 1000.0 / FLAT_KMH * 60.0
        self.d = children_of(B)
        self.edge_pos = pd.Index(E['edge_id'].values)

    def graph(self, usable):
        # Both directions of every usable edge, the cheapest between each ordered pair of nodes, and the
        # arcs from the source to the existing schools.
        idx = np.nonzero(usable)[0]
        a = np.concatenate([self.u[idx], self.v[idx], np.full(len(self.f_node), self.src)])
        b = np.concatenate([self.v[idx], self.u[idx], self.f_node])
        w = np.concatenate([self.w[idx], self.w[idx], self.f_conn])
        keep = a != b
        a, b, w = a[keep], b[keep], np.maximum(w[keep], 1e-9)
        order = np.lexsort((w, b, a))
        a, b, w = a[order], b[order], w[order]
        first = np.ones(len(a), bool)
        first[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
        return csr_matrix((w[first], (a[first], b[first])), shape=(self.n, self.n))

    def coverage(self, G, new_nodes):
        # Children within the limit of a school. Existing schools take any number; each new school at
        # most CAPACITY, assigned by a linear programme among the blocks no existing school reaches.
        dist = dijkstra(G, directed=True, indices=self.src, limit=LIMIT)[self.bnode] + self.bconn
        cov = dist <= LIMIT + 1e-9
        total = float(self.d[cov].sum())
        if len(new_nodes) == 0:
            return total, cov
        nodes = self.ids.get_indexer(new_nodes)
        nodes = nodes[nodes >= 0]
        if len(nodes) == 0:
            return total, cov
        left = np.nonzero(~cov & (self.d > 0))[0]
        dn = dijkstra(G, directed=True, indices=nodes, limit=LIMIT)[:, self.bnode[left]] + self.bconn[left][None, :]
        ss, bb = np.nonzero(dn <= LIMIT + 1e-9)
        if len(ss) == 0:
            return total, cov
        m = len(ss)
        dd = self.d[left][bb]
        A1 = csr_matrix((np.ones(m), (bb, np.arange(m))), shape=(len(left), m))
        A2 = csr_matrix((dd, (ss, np.arange(m))), shape=(len(nodes), m))
        res = milp(-dd, bounds=Bounds(0, 1),
                   constraints=[LinearConstraint(A1, -np.inf, 1.0), LinearConstraint(A2, -np.inf, CAPACITY)])
        return total - float(res.fun), cov


def children_of(B):
    # Children aged 6 to 11 by block. Counts withheld for confidentiality stand for 0 to 2 people and
    # are set to 1, as in notebook 04.
    raw = B['P_6A11']
    num = pd.to_numeric(raw, errors='coerce')
    withheld = raw.astype(str).str.strip().eq('*')
    return np.where(withheld, 1.0, num.fillna(0.0).values).astype(float)


def error_units(net):
    # Units of street that switch status together. Eligible edges are street edges whose status came
    # from the audit. Segment: eligible edges joined at nodes where only the two of them meet, with the
    # same street-class group and the same status. Edge: every eligible edge alone.
    E = net.E
    group = E['highway_class'].astype(str).map(CLASS_GROUP).values
    status = E['sidewalk_status'].astype(str).values if 'sidewalk_status' in E.columns else \
        np.where(net.no_sw, 'no sidewalk', 'sidewalk')
    link = E['link'].values.astype(bool) if 'link' in E.columns else np.zeros(len(E), bool)
    elig = pd.notna(group) & np.isin(status, STATUS_AUDITED) & ~link
    ne = len(E)
    out = {'edge': np.where(elig, np.arange(ne), -1)}
    ends = np.concatenate([net.u, net.v])
    eid = np.concatenate([np.arange(ne), np.arange(ne)])
    loop = np.concatenate([net.u == net.v, net.u == net.v])
    ends, eid = ends[~loop], eid[~loop]
    deg = np.bincount(ends, minlength=net.n)
    two = deg[ends] == 2
    t = pd.DataFrame({'node': ends[two], 'e': eid[two]}).sort_values(['node', 'e'])
    pair = t.groupby('node')['e'].agg(['first', 'last'])
    a, b = pair['first'].values, pair['last'].values
    ok = elig[a] & elig[b] & (group[a] == group[b]) & (status[a] == status[b]) & (a != b)
    A = coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(ne, ne))
    _, comp = connected_components(A, directed=False)
    out['segment'] = np.where(elig, comp, -1)
    cell = np.array([f'{g}|{s}' for g, s in zip(group, status)], dtype=object)
    cell[~elig] = ''
    return out, cell, elig


# ---------------------------------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------------------------------
def read_plans(metro):
    P = pd.read_parquet(os.path.join(PLAN_DIR, f'07_{metro}_plans.parquet'))
    P = P[(P['limit'].astype(int) == LIMIT) & (P['candidates'].astype(str) == CANDIDATES)]
    ge = pd.read_parquet(os.path.join(INSTANCE_DIR, f'{metro}_T{LIMIT}_gap_edges.parquet'))

    def items(kind, p, L, item):
        t = P[(P['plan'] == kind) & np.isclose(P['p'].astype(float), p) & np.isclose(P['L'].astype(float), L)
              & (P['item'] == item)]
        return t['id'].astype(str).values

    def edges_of(gaps):
        return ge.loc[ge['gap'].astype(int).isin([int(g) for g in gaps]), 'edge_id'].values

    def nodes_of(ids):
        return np.array([int(float(x)) for x in ids], dtype=np.int64)

    plans = {}
    for p, L in BUDGET_POINTS:
        plans[('joint', p, L)] = (nodes_of(items('joint', p, L, 'school')), edges_of(items('joint', p, L, 'gap')))
        plans[('union', p, L)] = (nodes_of(items('schools alone', p, 0, 'school')),
                                  edges_of(items('sidewalk alone', 0, L, 'gap')))
    return plans


# ---------------------------------------------------------------------------------------------------
# One metro
# ---------------------------------------------------------------------------------------------------
def evaluate(net, no_sw, plans):
    # Baseline coverage and the gain of every plan for one sidewalk status.
    base_usable = ~no_sw
    base, base_cov = net.coverage(net.graph(base_usable), [])
    out = {'baseline_covered': base}
    for (kind, p, L), (nodes, edges) in plans.items():
        built = np.isin(net.E['edge_id'].values, edges)
        val, _ = net.coverage(net.graph(base_usable | built), nodes)
        out[f'{kind}_p{p}_L{L}'] = val - base
        out[f'built_km_with_sidewalk_{kind}_p{p}_L{L}'] = float(net.E['length'].values[built & ~no_sw].sum() / 1000.0)
    return out, base_cov


def run_metro(metro, rates, metro_index):
    t0 = time.time()
    net = Network(metro)
    plans = read_plans(metro)
    units, cell, elig = error_units(net)
    inst_blocks = pd.read_parquet(os.path.join(INSTANCE_DIR, f'{metro}_T{LIMIT}_blocks.parquet'))
    log(f'{metro}: {len(net.E)} edges, {int(elig.sum())} switchable, {len(net.d)} blocks; '
        f'{round((time.time() - t0) / 60, 1)} min')

    # recorded status: check against script 07
    rec, base_cov = evaluate(net, net.no_sw, plans)
    uncovered = float(net.d[~base_cov].sum())
    chk = pd.read_parquet(os.path.join(TABLE_DIR, f'07_{metro}_checks.parquet'))
    check_rows = [{'metro': metro, 'item': 'children not covered at baseline',
                   'this_script': round(uncovered, 1), 'script_06_or_07': round(float(inst_blocks['children'].sum()), 1)}]
    for p, L in BUDGET_POINTS:
        r = chk[(chk['p'] == p) & np.isclose(chk['L'].astype(float), L)]
        for kind, col in [('joint', 'joint_retimed'), ('union', 'union_retimed')]:
            check_rows.append({'metro': metro, 'item': f'{kind} p={p} L={L}, children gained',
                               'this_script': round(rec[f'{kind}_p{p}_L{L}'], 1),
                               'script_06_or_07': round(float(r[col].iloc[0]), 1) if len(r) else np.nan})
    log(f'{metro}: recorded status evaluated; {round((time.time() - t0) / 60, 1)} min')

    # units and their length by cell
    length = net.E['length'].values
    unit_rows = []
    for unit in UNITS:
        uid = units[unit]
        for c in sorted(set(cell[elig])):
            msk = elig & (cell == c)
            unit_rows.append({'metro': metro, 'unit': unit, 'cell': c, 'edges': int(msk.sum()),
                              'units': int(len(np.unique(uid[msk]))), 'km': round(length[msk].sum() / 1000, 1)})

    rate_of = {f'{g}|{s}': (a, b) for g, s, a, b in rates[['group', 'audit', 'a', 'b']].itertuples(index=False)}
    cells = sorted(set(cell[elig]))
    rows = []
    for ui, unit in enumerate(UNITS):
        cdir = os.path.join(CHECK_DIR, f'{metro}_{unit}')
        os.makedirs(cdir, exist_ok=True)
        uid = units[unit]
        # all edges of a unit share one cell
        u_ids, first = np.unique(uid[elig], return_index=True)
        u_cell = cell[elig][first]
        pos = np.searchsorted(u_ids, uid[elig])
        for s in range(N_SCENARIOS):
            path = os.path.join(cdir, f's{s:03d}.pkl')
            if os.path.exists(path):
                try:
                    with open(path, 'rb') as f:
                        rows.append(pickle.load(f))
                    continue
                except Exception:
                    pass
            ts = time.time()
            rng = np.random.default_rng(np.random.SeedSequence([SEED, metro_index, ui, s]))
            drawn = {c: rng.beta(*rate_of[c]) if c in rate_of else 0.0 for c in cells}
            flip_u = rng.random(len(u_ids)) < np.array([drawn[c] for c in u_cell])
            flip = np.zeros(len(net.E), bool)
            flip[np.nonzero(elig)[0]] = flip_u[pos]
            no_sw = net.no_sw ^ flip
            out, _ = evaluate(net, no_sw, plans)
            out.update({'metro': metro, 'unit': unit, 'scenario': s,
                        'km_sidewalk_to_none': float(length[flip & ~net.no_sw].sum() / 1000),
                        'km_none_to_sidewalk': float(length[flip & net.no_sw].sum() / 1000),
                        'seconds': round(time.time() - ts, 2)})
            out.update({f'rate_{c}': round(float(drawn[c]), 4) for c in cells})
            save_atomic(out, path)
            rows.append(out)
            if (s + 1) % 10 == 0:
                log(f'{metro} {unit}: {s + 1} of {N_SCENARIOS} scenarios; {round((time.time() - t0) / 60, 1)} min')
    sc = pd.DataFrame(rows)
    sc.to_parquet(os.path.join(TABLE_DIR, f'09_{metro}_scenarios.parquet'), index=False)

    summ = []
    for unit in UNITS:
        t = sc[sc['unit'] == unit]
        for p, L in BUDGET_POINTS:
            j, u = t[f'joint_p{p}_L{L}'].values, t[f'union_p{p}_L{L}'].values
            C = j - u
            rj, ru = rec[f'joint_p{p}_L{L}'], rec[f'union_p{p}_L{L}']
            kp, lo_p, hi_p = wilson(int((C > 0.5).sum()), len(C))
            k0, lo_0, hi_0 = wilson(int((C > -0.5).sum()), len(C))
            q = lambda x, a: round(float(np.quantile(x, a)), 1)
            summ.append({'metro': metro, 'unit': unit, 'p': p, 'L': L, 'scenarios': len(t),
                         'joint_recorded': round(rj, 1), 'joint_mean': round(j.mean(), 1), 'joint_p05': q(j, 0.05),
                         'joint_p50': q(j, 0.5), 'joint_p95': q(j, 0.95),
                         'joint_mean_pct_of_recorded': round(100 * j.mean() / rj, 1) if rj > 0 else np.nan,
                         'union_recorded': round(ru, 1), 'union_mean': round(u.mean(), 1), 'union_p05': q(u, 0.05),
                         'union_p95': q(u, 0.95),
                         'union_mean_pct_of_recorded': round(100 * u.mean() / ru, 1) if ru > 0 else np.nan,
                         'C_recorded': round(rj - ru, 1), 'C_mean': round(C.mean(), 1), 'C_p05': q(C, 0.05),
                         'C_p95': q(C, 0.95), 'pct_C_positive': kp, 'pct_C_positive_lo': lo_p,
                         'pct_C_positive_hi': hi_p, 'pct_C_not_negative': k0, 'pct_C_not_negative_lo': lo_0,
                         'pct_C_not_negative_hi': hi_0,
                         'joint_built_km_with_sidewalk_mean': round(t[f'built_km_with_sidewalk_joint_p{p}_L{L}'].mean(), 2),
                         'baseline_change_mean': round(t['baseline_covered'].mean() - rec['baseline_covered'], 1)})
    summary = pd.DataFrame(summ)
    summary.to_parquet(os.path.join(TABLE_DIR, f'09_{metro}_summary.parquet'), index=False)
    switched = sc.groupby('unit')[['km_sidewalk_to_none', 'km_none_to_sidewalk', 'seconds']].mean().round(2).reset_index()
    switched.insert(0, 'metro', metro)
    log(f'{metro}: done, {round((time.time() - t0) / 60, 1)} min')
    return {'checks': pd.DataFrame(check_rows), 'units': pd.DataFrame(unit_rows), 'summary': summary,
            'switched': switched, 'minutes': round((time.time() - t0) / 60, 1)}


def write_report(rates, results, path):
    cat = lambda k: pd.concat([r[k] for r in results.values()], ignore_index=True) if results else pd.DataFrame()
    sm = cat('summary')
    main = sm[sm['unit'] == UNITS[0]][['metro', 'p', 'L', 'joint_recorded', 'joint_mean', 'joint_p05', 'joint_p95',
                                       'joint_mean_pct_of_recorded', 'union_recorded', 'union_mean',
                                       'C_recorded', 'C_mean', 'C_p05', 'C_p95', 'pct_C_positive',
                                       'pct_C_positive_lo', 'pct_C_positive_hi']] if len(sm) else sm
    lines = ['# 09 Robustness of the plans to errors in the sidewalk audit', '',
             f'written (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}', '',
             '## Settings', '',
             f'- metros: {list(results)}',
             f'- limit {LIMIT} minutes; capacity of a new school {CAPACITY}; candidates {CANDIDATES}; budget points {BUDGET_POINTS}',
             f'- units of error {UNITS} (first is the main case); scenarios per unit {N_SCENARIOS}; seed {SEED}',
             f'- Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}', '',
             '## Error rates', '',
             'Edges in disagreement with the OpenStreetMap sidewalk tag (notebook 05), pooled over the metros, with the mean and '
             '95 per cent interval of the Jeffreys posterior from which each scenario draws its rate. Rows audit sidewalk: rate at which an '
             'edge recorded with a sidewalk is switched to none. Rows audit no sidewalk: the reverse.', '',
             md_table(rates[['group', 'audit', 'edges', 'edges_disagree', 'pct_edges_disagree', 'jeffreys_mean_pct',
                             'jeffreys_lo_pct', 'jeffreys_hi_pct']]), '',
             '## Switchable street by cell and unit', '',
             md_table(cat('units')), '',
             '## Check with the recorded status', '',
             'With no switched edge this script should reproduce the children not covered at baseline (notebook 06) and the re-timed '
             'gains of the plans (script 07).', '',
             md_table(cat('checks')), '',
             '## Street switched per scenario', '',
             'Mean kilometres switched per scenario and mean seconds per scenario.', '',
             md_table(cat('switched')), '',
             '## Main results, error by street segment', '',
             'Children gained over the baseline of the same scenario. C = joint minus union. pct_C_positive: share of scenarios where '
             'the joint plan gains more children than the union, with a Wilson 95 per cent interval.', '',
             md_table(main), '',
             '## All results', '',
             md_table(sm), '',
             '## Run time', '',
             md_table(pd.DataFrame([{'metro': m, 'minutes': r['minutes']} for m, r in results.items()])), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def missing_inputs(metro):
    need = [os.path.join(ACCESS_DIR, f'{metro}_{k}.parquet') for k in ('edge_times', 'block_access', 'facilities')] + \
           [os.path.join(INSTANCE_DIR, f'{metro}_T{LIMIT}_{k}.parquet') for k in ('blocks', 'gap_edges')] + \
           [os.path.join(PLAN_DIR, f'07_{metro}_plans.parquet'), os.path.join(TABLE_DIR, f'07_{metro}_checks.parquet')]
    return [p for p in need if not os.path.exists(p)]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Robustness of the plans to errors in the sidewalk audit.')
    ap.add_argument('--root', default=ROOT, help='folder that holds Data and Results')
    ap.add_argument('--only', nargs='+', default=ONLY, help='metros to process, in order')
    args = ap.parse_args(argv)
    set_paths(args.root)
    for d in (TABLE_DIR, REPORT_DIR, CHECK_DIR):
        os.makedirs(d, exist_ok=True)
    log(f'start; root {ROOT}; metros {args.only}; SciPy {scipy.__version__}')
    rate_path = os.path.join(VALID_DIR, 'audit_osm_disagreement.parquet')
    missing = {m: missing_inputs(m) for m in args.only}
    missing = {m: v for m, v in missing.items() if v}
    if not os.path.exists(rate_path):
        missing['all'] = [rate_path]
    if missing:
        for m, v in missing.items():
            for p_ in v:
                log(f'missing input for {m}: {p_}')
        log('stopped: copy the missing files and run again')
        return 1
    rates = read_rates()
    keep_awake(True)
    results = {}
    for metro in args.only:
        results[metro] = run_metro(metro, rates, ALL_METROS.index(metro) if metro in ALL_METROS else 99)
    keep_awake(False)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')
    path = os.path.join(REPORT_DIR, f'report_09_audit_robustness_{stamp}.md')
    write_report(rates, results, path)
    log(f'report: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
