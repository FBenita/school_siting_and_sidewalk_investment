"""
12. How much planning schools and sidewalk together is worth, and what could change it

Script 07 compares the joint plan of new schools and new sidewalk with the union of a schools-alone
plan and a sidewalk-alone plan. This script asks seven further questions about that comparison.

1. Capacity ceiling. Every child that a joint plan assigns to an existing school could reach it with
   the same sidewalk and no new school, so that part of the coverage is at most the best sidewalk-alone
   coverage. New schools take at most p Q children. Hence F_J <= U_W + p Q, with U_W the bound of the
   sidewalk-alone solve, and C = F_J - F_SEP <= U_W + p Q - F_SEP. This bound needs no joint solve. It is
   computed for every plan of the grid of script 07 and compared with the bound of the joint solve.
2. Sequential planning. Sidewalk first: the sidewalk-alone plan is kept and the schools are chosen
   given it. Schools first: the schools-alone plan is kept and the sidewalk is chosen given it. If a
   sequence recovers most of C, the two programmes only need to exchange plans before the second one
   is fixed.
3. New routes to new schools. The joint plan and the union are evaluated again with every route to a
   new school limited to those that need no new sidewalk. The drop is the coverage that depends on
   sidewalk that opens a route to a new school, the complementarity of the two levers.
4. Blocks that gain or lose. For every plan of the grid, the children in blocks that the joint plan
   covers more than the union, and less, overall and for the most marginalised (AGEBs of high or very
   high marginalisation), from the block gains of script 07.
5. Seats at existing schools. Script 07 lets existing schools take every child who reaches them.
   Enrolment by school is not available, so three hypothetical numbers of free seats per existing
   school, a quarter, half and all of the capacity of a new school, are imposed on the children not
   covered at baseline. Schools alone, sidewalk alone, their union and the joint plan are solved again.
6. One budget. Script 07 compares plans of a grid of p and L under r p + L <= B. Here the joint model
   is solved with that single constraint, so that every split of the budget is allowed.
7. Streets not audited. Script 07 lets children walk on streets that the census audit did not cover.
   The baseline, the joint plan and the union are evaluated again with those streets treated as having
   no sidewalk, on the network of script 09. The plans are not chosen again.

How to run
    python 12_coordination_checks.py
    python 12_coordination_checks.py --only metro_zacatecas_guadalupe
    python 12_coordination_checks.py --root "D:/another/folder"

Requirements: as script 07. The files 07_joint_optimisation.py, 09_audit_robustness.py and common.py
must be in the same folder: this script uses the model of script 07 and the network evaluation of
script 09.

Inputs, under ROOT: those of scripts 07 and 09, and
    Results/plans/07_<metro>_plans.parquet, Results/tables/07_<metro>_grid.parquet,
    Results/tables/07_<metro>_budget.parquet and Results/tables/07_<metro>_block_gains.parquet.

Outputs, under ROOT
    Results/checkpoints/12/<metro>/<key>.pkl: one file per solve. A run that stops starts again where
        it stopped.
    Results/tables/12_<metro>_<table>.parquet.
    Results/reports/report_12_coordination_checks_<timestamp>.md, 12_log.txt and 12_gurobi.log.

Solves use the gap, time limit and root method of script 07. Every solve reports its gap.
"""
import argparse
import importlib.util
import os
import pickle
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix

from common import log_line, md_table

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


J7 = load_module('joint07', '07_joint_optimisation.py')
A9 = load_module('audit09', '09_audit_robustness.py')
gp, GRB = J7.gp, J7.GRB

# ---------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------
ROOT = J7.ROOT
ALL_METROS = list(J7.ALL_METROS)
ONLY = list(ALL_METROS)
LIMIT = J7.LIMIT
CAPACITY = J7.CAPACITY
CANDIDATES = J7.CANDIDATES
BUDGET_POINTS = list(J7.BUDGET_POINTS)
TIME_LIMIT = J7.TIME_LIMIT
MIP_GAP = J7.MIP_GAP
# Free seats per existing school for children not covered at baseline: a quarter, half and all of the
# design capacity of a new school. Hypothetical, because enrolment by school is not available.
SEATS_EXISTING = {'quarter of Q': CAPACITY / 4, 'half of Q': CAPACITY / 2, 'Q': float(CAPACITY)}
# One budget: kilometres of sidewalk that cost as much as one school, and budgets in kilometres, around
# the cost ratios where the best plan of the grid of script 07 stops opening schools.
ONE_BUDGET_R = [2, 5, 10, 20]
ONE_BUDGET_B = [20, 50]
STRICT_STATUSES = ['not audited']           # street status treated as no sidewalk in question 7
MARGINALISED = ['Muy alto', 'Alto']


def set_paths(root):
    global ROOT, CHECK_DIR, LOG_PATH, GRB_LOG
    ROOT = root
    J7.set_paths(root)
    A9.set_paths(root)
    CHECK_DIR = os.path.join(ROOT, 'Results', 'checkpoints', '12')
    LOG_PATH = os.path.join(J7.REPORT_DIR, '12_log.txt')
    GRB_LOG = os.path.join(J7.REPORT_DIR, '12_gurobi.log')


set_paths(ROOT)


def log(msg):
    log_line(msg, LOG_PATH)


def start_gurobi():
    if gp is None:
        log('stopped: gurobipy is not installed (py -m pip install gurobipy)')
        return False
    try:
        env = gp.Env(empty=True)
        env.setParam('OutputFlag', 1)
        env.setParam('LogToConsole', 0)
        env.setParam('LogFile', GRB_LOG)
        env.setParam('Threads', J7.THREADS)
        env.setParam('Method', J7.GUROBI_METHOD)
        env.start()
    except gp.GurobiError as e:
        log(f'stopped: Gurobi licence problem: {e}')
        return False
    J7.GRB_ENV = env
    return True


def cached(metro, key, fn):
    d = os.path.join(CHECK_DIR, metro)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, key + '.pkl')
    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                return J7.unpack(pickle.load(f))
        except Exception:
            pass
    out = fn()
    J7.save_atomic(J7.pack(out), path)
    gap = out.get('gap', np.nan)
    log(f'{metro} {key}: value {out.get("value", np.nan):.1f}' + (f', gap {100 * gap:.3f} %' if np.isfinite(gap) else '')
        + f', {out.get("seconds", 0.0):.0f} s')
    return out


def r1(x):
    return round(float(x), 1) if x is not None and np.isfinite(x) else np.nan


def gap_pct(sol):
    g = sol.get('gap', np.nan)
    return round(100 * g, 3) if np.isfinite(g) else np.nan


# ---------------------------------------------------------------------------------------------------
# Plans of script 07
# ---------------------------------------------------------------------------------------------------
class Plans:
    # Schools (network nodes) and built edges of the plans of script 07.

    def __init__(self, metro, gap_edges):
        P = pd.read_parquet(os.path.join(J7.PLAN_DIR, f'07_{metro}_plans.parquet'))
        self.P = P[(P['limit'].astype(int) == LIMIT) & (P['candidates'].astype(str) == CANDIDATES)]
        self.ge = gap_edges

    def get(self, kind, p, L):
        t = self.P[(self.P['plan'] == kind) & np.isclose(self.P['p'].astype(float), p) & np.isclose(self.P['L'].astype(float), L)]
        nodes = np.array([int(float(x)) for x in t.loc[t['item'] == 'school', 'id']], dtype=np.int64)
        gaps = [int(x) for x in t.loc[t['item'] == 'gap', 'id']]
        edges = self.ge.loc[self.ge['gap'].astype(int).isin(gaps), 'edge_id'].values
        return nodes, edges

    def best(self, p, L):
        # The plan of script 07 for a cell of the grid: joint plan, or the single-lever plan on the edges.
        if p > 0 and L > 0:
            return self.get('joint', p, L)
        if L == 0:
            return self.get('schools alone', p, 0)
        return self.get('sidewalk alone', 0, L)


# ---------------------------------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------------------------------
def add_existing_capacity(M, seats):
    # At most `seats` children not covered at baseline assigned to each existing school.
    g = M._gurobi()
    ov, _ = M.slices['v']
    sc = M.inst['schools']
    existing = set(sc.loc[sc['kind'] == 'existing', 'school'])
    idx = np.nonzero(M.pair['school'].isin(existing).values)[0]
    codes, uniq = pd.factorize(M.pair['school'].values[idx])
    A = csr_matrix((M.dv[idx], (codes, ov + idx)), shape=(len(uniq), M.n))
    g['m'].addMConstr(A, gp.MVar.fromlist(g['V']), GRB.LESS_EQUAL, np.full(len(uniq), float(seats)))
    g['m'].update()
    return len(uniq)


def add_one_budget_row(M):
    # Row r * (schools) + (kilometres) <= B, inactive until its coefficients and right-hand side are set.
    g = M._gurobi()
    ox, nx = M.slices['x']
    oy, ny = M.slices['y']
    cols = np.r_[ox + np.arange(nx), oy + np.arange(ny)]
    A = csr_matrix((np.r_[np.ones(nx), M.glen_km], (np.zeros(nx + ny, int), cols)), shape=(1, M.n))
    g['m'].addMConstr(A, gp.MVar.fromlist(g['V']), GRB.LESS_EQUAL, np.array([1e9]))
    g['m'].update()
    return g['m'].getConstrs()[-1]


def no_new_routes_instance(inst):
    # Instance in which a new school can be reached only by routes that need no new sidewalk.
    sc, op = inst['schools'], inst['options']
    cand = set(sc.loc[sc['kind'] == 'candidate', 'school'])
    nonempty = set(inst['gapsets']['gapset_id'].unique())
    keep = ~(op['school'].isin(cand) & op['gapset_id'].isin(nonempty))
    out = dict(inst)
    out['options'] = op[keep]
    return out


# ---------------------------------------------------------------------------------------------------
# One metro
# ---------------------------------------------------------------------------------------------------
def run_metro(metro):
    t0 = time.time()
    J7.CURRENT_METRO = metro
    inst = J7.load_instance(os.path.join(J7.INSTANCE_DIR, f'{metro}_T{LIMIT}_'))
    plans = Plans(metro, inst['gap_edges'])
    G7 = pd.read_parquet(os.path.join(J7.TABLE_DIR, f'07_{metro}_grid.parquet'))
    B7 = pd.read_parquet(os.path.join(J7.TABLE_DIR, f'07_{metro}_budget.parquet'))
    out = {}

    def cell(p, L):
        return G7[(G7['p'] == p) & np.isclose(G7['L'].astype(float), L)].iloc[0]

    # 1. capacity ceiling on the whole grid
    rows = []
    for _, r in G7[(G7['p'] > 0) & (G7['L'] > 0)].iterrows():
        uw = float(cell(0, r['L'])['bound'])
        ceiling_c = uw + CAPACITY * r['p'] - r['union']
        solver_c = r['bound'] - r['union']
        rows.append({'metro': metro, 'p': int(r['p']), 'L': r['L'], 'joint': r['joint'], 'union': r['union'],
                     'C': r['planning_together_C'], 'sidewalk_alone_bound': uw,
                     'C_upper_solver': r1(solver_c), 'C_upper_capacity': r1(ceiling_c),
                     'C_upper': r1(min(solver_c, ceiling_c)),
                     'schools_alone_fill_all_seats': bool(abs(r['schools_alone'] - CAPACITY * r['p']) < 0.5),
                     'joint_at_capacity_ceiling': bool(abs(uw + CAPACITY * r['p'] - r['joint']) < 1.0)})
    out['ceiling'] = pd.DataFrame(rows)
    log(f'{metro}: capacity ceiling done')

    # 4. blocks that gain or lose, from the block gains of script 07
    BG = pd.read_parquet(os.path.join(J7.TABLE_DIR, f'07_{metro}_block_gains.parquet'))
    BA = pd.read_parquet(os.path.join(J7.ACCESS_DIR, f'{metro}_block_access.parquet'))[['CVEGEO', 'GM_2020']]
    BG = BG[BG['plan'].isin(['joint', 'union of separate plans'])]
    W = BG.pivot_table(index=['p', 'L', 'CVEGEO'], columns='plan', values='share_gained', aggfunc='first').reset_index()
    W = W.merge(BG[['CVEGEO', 'children']].drop_duplicates('CVEGEO'), on='CVEGEO').merge(BA, on='CVEGEO', how='left')
    W['delta'] = W['children'] * (W['joint'] - W['union of separate plans'])
    W['prio'] = W['GM_2020'].isin(MARGINALISED)
    rows = []
    for (p, L), t in W.groupby(['p', 'L']):
        g_, l_ = t[t['delta'] > 0.5], t[t['delta'] < -0.5]
        rows.append({'metro': metro, 'p': int(p), 'L': L, 'net_change': r1(t['delta'].sum()),
                     'children_gained_in_blocks_that_gain': r1(g_['delta'].sum()), 'blocks_that_gain': len(g_),
                     'children_lost_in_blocks_that_lose': r1(-l_['delta'].sum()), 'blocks_that_lose': len(l_),
                     'most_marginalised_gained': r1(g_.loc[g_['prio'], 'delta'].sum()),
                     'most_marginalised_lost': r1(-l_.loc[l_['prio'], 'delta'].sum())})
    out['blocks'] = pd.DataFrame(rows)
    log(f'{metro}: blocks that gain or lose done')

    # main model of script 07
    M = J7.Model(inst, CANDIDATES, 3, CAPACITY)
    S = {p: M.fix_from_plan(*plans.get('schools alone', p, 0)) for p, _ in BUDGET_POINTS}
    Wp = {L: M.fix_from_plan(*plans.get('sidewalk alone', 0, L)) for _, L in BUDGET_POINTS}

    def solve(key, Mq, p, L, **kw):
        return Mq.cap_bound(cached(metro, key, lambda: Mq.solve(p, L, time_limit=TIME_LIMIT, gap=MIP_GAP, **kw)))

    # 2. sequential planning, and 3. new routes to new schools
    seq_rows, dep_rows = [], []
    Mn = J7.Model(no_new_routes_instance(inst), CANDIDATES, 3, CAPACITY)
    for p, L in BUDGET_POINTS:
        c = cell(p, L)
        u = solve(f'union_p{p}_L{L}', M, p, L, fix_x=S[p][0], fix_y=Wp[L][1])
        sw_first = solve(f'sidewalk_first_p{p}_L{L}', M, p, L, fix_y=Wp[L][1], start=(S[p][0], Wp[L][1]))
        sc_first = solve(f'schools_first_p{p}_L{L}', M, p, L, fix_x=S[p][0], start=(S[p][0], Wp[L][1]))
        C = c['joint'] - u['value']
        share = lambda v: round(100 * (v - u['value']) / C, 1) if C > 0.5 else np.nan
        seq_rows.append({'metro': metro, 'p': p, 'L': L, 'union': r1(u['value']), 'joint': c['joint'],
                         'joint_gap_pct': c['gap_pct'], 'C': r1(C),
                         'sidewalk_first': r1(sw_first['value']), 'sidewalk_first_gap_pct': gap_pct(sw_first),
                         'sidewalk_first_pct_of_C': share(sw_first['value']),
                         'schools_first': r1(sc_first['value']), 'schools_first_gap_pct': gap_pct(sc_first),
                         'schools_first_pct_of_C': share(sc_first['value']),
                         'sidewalk_first_beats_joint': bool(sw_first['value'] > c['joint'] + 0.5),
                         'schools_first_beats_joint': bool(sc_first['value'] > c['joint'] + 0.5)})
        for kind, (nodes, edges) in [('joint', plans.get('joint', p, L)),
                                     ('union', (plans.get('schools alone', p, 0)[0], plans.get('sidewalk alone', 0, L)[1]))]:
            fx, fy = M.fix_from_plan(nodes, edges)
            full = solve(f'{kind}_fixed_p{p}_L{L}', M, p, L, fix_x=fx, fix_y=fy)
            nx, ny = Mn.fix_from_plan(nodes, edges)
            nonew = cached(metro, f'{kind}_no_new_routes_p{p}_L{L}',
                           lambda: Mn.solve(p, L, fix_x=nx, fix_y=ny, time_limit=TIME_LIMIT, gap=MIP_GAP))
            dep_rows.append({'metro': metro, 'p': p, 'L': L, 'plan': kind, 'children': r1(full['value']),
                             'children_without_new_routes_to_new_schools': r1(nonew['value']),
                             'depends_on_new_routes_to_new_schools': r1(full['value'] - nonew['value']),
                             'pct_of_plan': round(100 * (full['value'] - nonew['value']) / full['value'], 2)
                             if full['value'] > 0 else np.nan})
        log(f'{metro}: sequential and new routes p = {p}, L = {L} done')
    Mn.close()
    out['sequential'] = pd.DataFrame(seq_rows)
    out['new_routes'] = pd.DataFrame(dep_rows)

    # 6. one budget, on the main model
    row = add_one_budget_row(M)
    g = M._gurobi()
    ox, nx = M.slices['x']
    ob_rows = []
    for r in ONE_BUDGET_R:
        for j in range(nx):
            g['m'].chgCoeff(row, g['V'][ox + j], float(r))
        g['m'].update()
        for Bk in ONE_BUDGET_B:
            b7 = B7[np.isclose(B7['km_per_school'], r) & np.isclose(B7['budget_km'], Bk)].iloc[0]
            start = M.fix_from_plan(*plans.best(int(b7['joint_p']), float(b7['joint_L'])))
            row.RHS = float(Bk)
            pmax = int(np.floor(Bk / r))
            sol = solve(f'one_budget_r{r}_B{Bk}', M, pmax, Bk, start=start)
            row.RHS = 1e9
            schools = int(np.round(sol['x']).sum()) if 'x' in sol else np.nan
            km = float(M.glen_km[np.asarray(sol['y']) > 0.5].sum()) if 'y' in sol else np.nan
            ob_rows.append({'metro': metro, 'km_per_school': r, 'budget_km': Bk,
                            'grid_best': b7['joint'], 'grid_p': int(b7['joint_p']), 'grid_L': b7['joint_L'],
                            'direct': r1(sol['value']), 'direct_gap_pct': gap_pct(sol), 'direct_schools': schools,
                            'direct_km': round(km, 2), 'direct_gain_over_grid': r1(sol['value'] - b7['joint'])})
    out['one_budget'] = pd.DataFrame(ob_rows)
    M.close()
    log(f'{metro}: one budget done')

    # 5. seats at existing schools
    rows = []
    for name, seats in SEATS_EXISTING.items():
        Mc = J7.Model(inst, CANDIDATES, 3, CAPACITY)
        n_existing = add_existing_capacity(Mc, seats)
        tag = name.replace(' ', '_')
        for p, L in BUDGET_POINTS:
            s_ = solve(f'seats_{tag}_schools_p{p}', Mc, p, 0, start=(S[p][0], np.zeros(Mc.slices['y'][1])))
            w_ = solve(f'seats_{tag}_sidewalk_L{L}', Mc, 0, L, start=(np.zeros(Mc.slices['x'][1]), Wp[L][1]))
            u_ = solve(f'seats_{tag}_union_p{p}_L{L}', Mc, p, L, fix_x=s_['x'], fix_y=w_['y'])
            j_ = solve(f'seats_{tag}_joint_p{p}_L{L}', Mc, p, L, start=(s_['x'], w_['y']))
            if not np.isfinite(j_['value']) or u_['value'] > j_['value']:
                j_ = dict(u_, bound=j_['bound'], gap=(j_['bound'] - u_['value']) / max(j_['bound'], 1e-9))
            ceiling = w_['bound'] + CAPACITY * p - u_['value']
            rows.append({'metro': metro, 'seats_per_existing_school': name, 'existing_schools': n_existing,
                         'p': p, 'L': L, 'schools_alone': r1(s_['value']), 'sidewalk_alone': r1(w_['value']),
                         'sidewalk_alone_gap_pct': gap_pct(w_), 'union': r1(u_['value']), 'joint': r1(j_['value']),
                         'joint_gap_pct': gap_pct(j_), 'I': r1(u_['value'] - s_['value'] - w_['value']),
                         'C': r1(j_['value'] - u_['value']),
                         'C_upper': r1(min(j_['bound'] - u_['value'], ceiling))})
        Mc.close()
        log(f'{metro}: seats {name} done')
    ref = [{'metro': metro, 'seats_per_existing_school': 'no limit', 'p': p, 'L': L,
            'schools_alone': cell(p, 0)['joint'], 'sidewalk_alone': cell(0, L)['joint'], 'union': cell(p, L)['union'],
            'joint': cell(p, L)['joint'], 'joint_gap_pct': cell(p, L)['gap_pct'], 'I': cell(p, L)['interaction_I'],
            'C': cell(p, L)['planning_together_C']} for p, L in BUDGET_POINTS]
    out['seats'] = pd.concat([pd.DataFrame(ref), pd.DataFrame(rows)], ignore_index=True)

    # 7. streets not audited treated as having no sidewalk
    net = A9.Network(metro)
    plans9 = A9.read_plans(metro)
    status = net.E['sidewalk_status'].astype(str).values
    strict = net.no_sw | np.isin(status, STRICT_STATUSES)
    broad_res, _ = A9.evaluate(net, net.no_sw, plans9)
    strict_res, _ = A9.evaluate(net, strict, plans9)
    km = net.E.groupby(net.E['sidewalk_status'].astype(str))['length'].sum() / 1000
    rows = [{'metro': metro, 'item': 'children covered at baseline', 'broad': r1(broad_res['baseline_covered']),
             'strict': r1(strict_res['baseline_covered'])}]
    for p, L in BUDGET_POINTS:
        for kind in ('joint', 'union'):
            k = f'{kind}_p{p}_L{L}'
            rows.append({'metro': metro, 'item': f'{kind} p={p} L={L}, children gained', 'broad': r1(broad_res[k]),
                         'strict': r1(strict_res[k])})
    out['not_audited'] = pd.DataFrame(rows)
    out['status_km'] = pd.DataFrame({'metro': metro, 'sidewalk_status': km.index, 'km': km.round(1).values})
    log(f'{metro}: streets not audited done; {round((time.time() - t0) / 60, 1)} min')

    for k, v in out.items():
        v.to_parquet(os.path.join(J7.TABLE_DIR, f'12_{metro}_{k}.parquet'), index=False)
    out['minutes'] = round((time.time() - t0) / 60, 1)
    return out


# ---------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------
SECTIONS = [
    ('Capacity ceiling', 'ceiling',
     'C_upper_solver: bound of the joint solve minus the union. C_upper_capacity: U_W + p Q - union, with U_W the bound of the '
     'sidewalk-alone solve. C_upper: the smaller of the two. joint_at_capacity_ceiling: the joint plan equals U_W + p Q.'),
    ('Sequential planning', 'sequential',
     'union: schools-alone and sidewalk-alone plans built together. sidewalk_first: sidewalk-alone plan kept, schools chosen given it. '
     'schools_first: schools-alone plan kept, sidewalk chosen given it. pct_of_C: share of C = joint - union that the sequence recovers.'),
    ('New routes to new schools', 'new_routes',
     'Children covered by the plan, and by the same plan when a new school can be reached only by routes that need no new sidewalk. '
     'The difference is the coverage that depends on new sidewalk leading to new schools.'),
    ('Blocks that gain or lose', 'blocks',
     'Children in blocks that the joint plan covers more (gain) or less (lose) than the union, for every plan of the grid with both levers. '
     'Most marginalised: blocks in AGEBs of high or very high marginalisation.'),
    ('Seats at existing schools', 'seats',
     'Hypothetical free seats per existing school for children not covered at baseline. no limit: script 07. '
     'C_upper: the smaller of the joint bound and the capacity ceiling, minus the union.'),
    ('One budget', 'one_budget',
     'Joint model solved with r p + L <= B as its only budget. grid_best: best plan of the grid of script 07 within the same budget. '
     'direct_schools and direct_km: the plan found.'),
    ('Streets not audited', 'not_audited',
     f'broad: rule of scripts 07 and 09. strict: street edges with status {STRICT_STATUSES} treated as having no sidewalk. '
     'Gains are over the baseline of the same rule. The plans are those of script 07, not chosen again.'),
    ('Length by sidewalk status', 'status_km', 'Kilometres of network edges by sidewalk status.'),
]


def write_report(results, path):
    lines = ['# 12 How much planning schools and sidewalk together is worth, and what could change it', '',
             f'written (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}', '',
             '## Settings', '',
             f'- metros: {list(results)}',
             f'- limit {LIMIT} minutes; capacity {CAPACITY}; candidates {CANDIDATES}; budget points {BUDGET_POINTS}',
             f'- seats per existing school {SEATS_EXISTING}; one budget r {ONE_BUDGET_R}, B {ONE_BUDGET_B}',
             f'- time limit {TIME_LIMIT} s; gap {MIP_GAP}; root method {J7.GUROBI_METHOD}, by metro {J7.GUROBI_METHOD_BY_METRO}',
             f'- Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, '
             f'Gurobi {".".join(str(x) for x in gp.gurobi.version()) if gp is not None else "none"}', '']
    for title, key, note in SECTIONS:
        T = pd.concat([r[key] for r in results.values() if key in r], ignore_index=True)
        lines += [f'## {title}', '', note, '', md_table(T), '']
    lines += ['## Run time', '', md_table(pd.DataFrame([{'metro': m, 'minutes': r['minutes']} for m, r in results.items()])), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def missing_inputs(metro):
    need = [os.path.join(J7.INSTANCE_DIR, f'{metro}_T{LIMIT}_{k}.parquet') for k in J7.INSTANCE_PARTS]
    need += [os.path.join(J7.ACCESS_DIR, f'{metro}_{k}.parquet') for k in ('edge_times', 'block_access', 'facilities')]
    need += [os.path.join(J7.PLAN_DIR, f'07_{metro}_plans.parquet')]
    need += [os.path.join(J7.TABLE_DIR, f'07_{metro}_{k}.parquet') for k in ('grid', 'budget', 'block_gains')]
    return [p for p in need if not os.path.exists(p)]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Checks of the gain of planning schools and sidewalk together.')
    ap.add_argument('--root', default=ROOT, help='folder that holds Data and Results')
    ap.add_argument('--only', nargs='+', default=ONLY, help='metros to process, in order')
    args = ap.parse_args(argv)
    set_paths(args.root)
    for d in (J7.TABLE_DIR, J7.REPORT_DIR, CHECK_DIR):
        os.makedirs(d, exist_ok=True)
    log(f'start; root {ROOT}; metros {args.only}')
    missing = {m: missing_inputs(m) for m in args.only}
    missing = {m: v for m, v in missing.items() if v}
    if missing:
        for m, v in missing.items():
            for p_ in v:
                log(f'missing input for {m}: {p_}')
        log('stopped: copy the missing files and run again')
        return 1
    if not start_gurobi():
        return 1
    J7.keep_awake(True)
    results = {m: run_metro(m) for m in args.only}
    J7.keep_awake(False)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')
    path = os.path.join(J7.REPORT_DIR, f'report_12_coordination_checks_{stamp}.md')
    write_report(results, path)
    log(f'report: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
