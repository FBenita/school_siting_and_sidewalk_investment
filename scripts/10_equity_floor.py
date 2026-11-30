"""
10. Cost of an equity floor for the most marginalised children

Script 07 chooses new schools and new sidewalk to bring the most children within a 15-minute walk of a
public primary school, without regard to who they are. This script adds a floor: the children gained
in the most marginalised blocks must be at least their share of the children not covered at baseline,
so that gains go to them at least in proportion to their need. It reports how many children in total
the floor costs, with the interval that the bounds of the solves allow, and the most marginalised
children that each budget can reach at the same time.

How to run
    python 10_equity_floor.py
    python 10_equity_floor.py --only metro_zacatecas_guadalupe
    python 10_equity_floor.py --root "D:/another/folder"

Requirements: as script 07. The files 07_joint_optimisation.py and common.py must be in the same
folder: this script uses the model of script 07, so that both solve exactly the same problem.

Inputs, under ROOT
    Data/instances/<metro>_T15_*.parquet: instance of notebook 06.
    Data/access/<metro>_block_access.parquet: marginalisation degree of each block (GM_2020).
    Results/plans/07_<metro>_plans.parquet and Results/tables/07_<metro>_grid.parquet: plans of script 07.

Outputs, under ROOT
    Results/checkpoints/10/<metro>_priority_groups/<key>.pkl: one file per solve. A run that stops
        starts again where it stopped.
    Results/tables/10_<metro>_floor.parquet: one row per budget point.
    Results/plans/10_<metro>_plans.parquet: schools and gaps of the plans with the floor, of the plans
        that reach the most marginalised children, and of the best plans that keep that reach.
    Results/reports/report_10_equity_floor_<timestamp>.md, 10_log.txt and 10_gurobi.log.

Most marginalised children
    Children aged 6 to 11 in blocks whose AGEB has a CONAPO marginalisation degree (2020) of Alto or
    Muy alto. The two top degrees are taken together because Muy alto alone holds too few children not
    covered at baseline in some metros (113 in Monterrey) for a floor on it to mean much. Blocks without
    a degree count as not marginalised.

Groups split by priority
    Notebook 06 merges blocks with the same options into groups, and the model assigns a share of the
    children of each group. For total coverage this is exact. For the floor it is not: a group that
    holds most marginalised and other blocks and is only partly covered would be credited with most
    marginalised children in proportion, while a block-level assignment could serve the most
    marginalised blocks first. Each group is therefore split into its most marginalised blocks and its
    other blocks before any solve. The two parts keep the options of the group, so the split model has
    the same total coverage for every plan and is exact for the floor as well. The report gives the
    number of groups split and the children in them, and checks the joint plan of script 07 in the
    split model against its value in script 07.

Share of the floor
    phi is the share of the most marginalised among all children not covered at baseline, including
    blocks that no route within the limit reaches and that therefore belong to no group.

Problems solved at each budget point (p new schools, L kilometres of new sidewalk)
    The model of script 07 with the split groups, with m_k the most marginalised children of group k
    and d_k all its children:
    1. Joint plan of script 07, with its schools and gaps fixed: children gained and most marginalised
       children gained.
    2. Floor. Maximise sum_k d_k sum_s v_ks subject to sum_k (phi d_k - m_k) sum_s v_ks <= 0. The joint
       plan and the plan of problem 3 are each evaluated with the floor on their fixed schools and
       gaps, and the better one is the starting solution. The cost of the floor is the gain of the joint
       plan minus the gain with the floor. Its interval runs from the joint plan minus the bound of the
       floor solve (at least zero) to the bound of the joint solve of script 07 minus the gain with the
       floor.
    3. Most marginalised. Maximise sum_k m_k sum_s v_ks: the most marginalised children that the budget
       can reach at the same time, with its bound.
    4. Best plan at that reach. Maximise sum_k d_k sum_s v_ks subject to sum_k m_k sum_s v_ks at least
       the value of problem 3, with schools and gaps free and the plan of problem 3 as the starting
       solution. When problem 3 did not close its gap, its value is the best known reach, not the most.
    Each solve has the gap and root method of script 07 and its time limit, six times longer in Oaxaca,
    and reports its gap. A bound above the children not covered (or the most marginalised among them)
    is replaced by that number.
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
_spec = importlib.util.spec_from_file_location('joint07', os.path.join(HERE, '07_joint_optimisation.py'))
J7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J7)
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
# Oaxaca: in script 07 its joint solves often stop at 600 s before the root relaxation is done, and the
# floor makes the model harder still, so its solves get six times longer.
TIME_LIMIT_BY_METRO = {'metro_oaxaca': 3600}
MIP_GAP = J7.MIP_GAP
MARGINALISED = ['Muy alto', 'Alto']


def set_paths(root):
    global ROOT, CHECK_DIR, LOG_PATH, GRB_LOG
    ROOT = root
    J7.set_paths(root)
    CHECK_DIR = os.path.join(ROOT, 'Results', 'checkpoints', '10')
    LOG_PATH = os.path.join(J7.REPORT_DIR, '10_log.txt')
    GRB_LOG = os.path.join(J7.REPORT_DIR, '10_gurobi.log')


set_paths(ROOT)


def log(msg):
    log_line(msg, LOG_PATH)


def start_gurobi():
    # Gurobi environment of this script, with its own log file, used by the model of script 07.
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


# ---------------------------------------------------------------------------------------------------
# Groups split by priority
# ---------------------------------------------------------------------------------------------------
def split_by_priority(inst, priority_blocks):
    # Splits every group that holds most marginalised and other blocks into two groups with the options
    # of the original group. Returns the new instance, the most marginalised children by group and a
    # summary of the split.
    b = inst['blocks'].copy()
    b['prio'] = b['CVEGEO'].astype(str).isin(priority_blocks)
    in_group = b['group'] >= 0
    kinds = b[in_group].groupby('group')['prio'].nunique()
    mixed = kinds.index[kinds > 1]
    next_id = int(b['group'].max()) + 1
    new_id = {g: next_id + i for i, g in enumerate(mixed)}
    b['new_group'] = b['group']
    sel = in_group & b['group'].isin(mixed) & b['prio']
    b.loc[sel, 'new_group'] = b.loc[sel, 'group'].map(new_id)
    mapping = b.loc[in_group, ['group', 'new_group']].drop_duplicates()
    op = inst['options'].merge(mapping, on='group').drop(columns='group').rename(columns={'new_group': 'group'})
    groups_old = inst['groups'].set_index('group')['children']
    groups = b[in_group].groupby('new_group', as_index=False)['children'].sum().rename(columns={'new_group': 'group'})
    check = float((b[in_group].groupby('group')['children'].sum() - groups_old.reindex(
        b.loc[in_group, 'group'].unique())).abs().max())
    out = dict(inst)
    out['options'] = op
    out['groups'] = groups
    out['blocks'] = b.drop(columns=['group', 'prio']).rename(columns={'new_group': 'group'})
    m_group = b[in_group & b['prio']].groupby('new_group')['children'].sum()
    mixed_children = float(b[in_group & b['group'].isin(mixed)]['children'].sum())
    summary = {'groups': int(b.loc[in_group, 'group'].nunique()), 'groups_split': int(len(mixed)),
               'children_in_split_groups': round(mixed_children, 1),
               'max_difference_group_children_vs_blocks': round(check, 3)}
    return out, m_group, summary


# ---------------------------------------------------------------------------------------------------
# Model with the floor
# ---------------------------------------------------------------------------------------------------
class FloorModel:
    # The model of script 07 with two more rows on the assignment variables v:
    #   floor row:  sum (phi d - m) v <= rhs, active with rhs = 0;
    #   reach row:  -sum m v <= rhs, active with rhs = -K (at least K most marginalised children).
    # Inactive rows get a right-hand side that no assignment can reach.

    def __init__(self, inst, m_group, phi):
        self.M = J7.Model(inst, CANDIDATES, 3, CAPACITY)
        M = self.M
        self.mv = pd.Series(m_group).reindex(M.pair['group'].values).fillna(0.0).values
        self.dv = M.dv
        self.phi = phi
        self.total = float(inst['groups']['children'].sum())
        self.cap_marg = float(pd.Series(m_group).sum())
        g = M._gurobi()
        ov, nv = M.slices['v']
        rows = np.r_[np.zeros(nv), np.ones(nv)].astype(int)
        cols = np.r_[ov + np.arange(nv), ov + np.arange(nv)]
        vals = np.r_[phi * self.dv - self.mv, -self.mv]
        A = csr_matrix((vals, (rows, cols)), shape=(2, M.n))
        self.off = {'floor': self.total + 1.0, 'reach': 1.0}
        g['m'].addMConstr(A, gp.MVar.fromlist(g['V']), GRB.LESS_EQUAL, np.array([self.off['floor'], self.off['reach']]))
        g['m'].update()
        C = g['m'].getConstrs()
        self.c_floor, self.c_reach = C[-2], C[-1]
        self.v_vars = g['V'][ov:ov + nv]

    def set_rows(self, floor=False, reach=None):
        self.c_floor.RHS = 0.0 if floor else self.off['floor']
        self.c_reach.RHS = -float(reach) if reach is not None else self.off['reach']

    def set_objective(self, weights):
        self.M._gurobi()['m'].setAttr('Obj', self.v_vars, [-float(w) for w in weights])

    def solve(self, p, L, floor=False, reach=None, objective='children', fix=None, start=None):
        self.set_rows(floor, reach)
        self.set_objective(self.mv if objective == 'marginalised' else self.dv)
        tl = TIME_LIMIT_BY_METRO.get(J7.CURRENT_METRO, TIME_LIMIT)
        fx, fy = (fix if fix is not None else (None, None))
        out = self.M._solve_gurobi(p, L, fx, fy, tl, MIP_GAP, start)
        self.set_rows(False, None)
        self.set_objective(self.dv)
        if 'v' in out:
            v = np.asarray(out['v'])
            out['children'] = float(self.dv @ v)
            out['marginalised'] = float(self.mv @ v)
            # No plan reaches more than the children not covered (or the most marginalised among them), so a
            # bound above that number, left by a solve stopped before its root relaxation, is replaced by it.
            cap = self.cap_marg if objective == 'marginalised' else self.total
            val = out['marginalised'] if objective == 'marginalised' else out['children']
            b = out.get('bound', np.nan)
            if not np.isfinite(b) or b > cap:
                out['bound'] = cap
            out['gap'] = (out['bound'] - val) / max(out['bound'], 1e-9) if out['bound'] > 0 else 0.0
        else:
            out['children'] = out['marginalised'] = np.nan
            out['bound'] = np.nan
        return out


# ---------------------------------------------------------------------------------------------------
# One metro
# ---------------------------------------------------------------------------------------------------
def cached(metro, key, fn):
    d = os.path.join(CHECK_DIR, f'{metro}_priority_groups')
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
    log(f'{metro} {key}: children {out.get("children", np.nan):.1f}, most marginalised {out.get("marginalised", np.nan):.1f}'
        + (f', gap {100 * gap:.3f} %' if np.isfinite(gap) else '') + f', {out.get("seconds", 0.0):.0f} s'
        + (f', status {out["status"]}' if 'status' in out else ''))
    return out


def run_metro(metro):
    t0 = time.time()
    J7.CURRENT_METRO = metro
    inst0 = J7.load_instance(os.path.join(J7.INSTANCE_DIR, f'{metro}_T{LIMIT}_'))
    B = pd.read_parquet(os.path.join(J7.ACCESS_DIR, f'{metro}_block_access.parquet'))[['CVEGEO', 'GM_2020']]
    blk = inst0['blocks'][['CVEGEO', 'children', 'group']].merge(B, on='CVEGEO', how='left')
    priority = set(blk.loc[blk['GM_2020'].isin(MARGINALISED), 'CVEGEO'].astype(str))
    info = {'children_not_covered': float(blk['children'].sum()),
            'marginalised_not_covered': float(blk.loc[blk['GM_2020'].isin(MARGINALISED), 'children'].sum()),
            'children_without_degree': float(blk.loc[blk['GM_2020'].isna(), 'children'].sum()),
            'children_in_no_group': float(blk.loc[blk['group'] < 0, 'children'].sum())}
    phi = info['marginalised_not_covered'] / info['children_not_covered']
    inst, m_group, split = split_by_priority(inst0, priority)
    info.update(split)
    FM = FloorModel(inst, m_group, phi)
    M = FM.M
    log(f'{metro}: model {M.size}; {split["groups_split"]} groups split; most marginalised share of children '
        f'not covered {100 * phi:.2f} %')
    P = pd.read_parquet(os.path.join(J7.PLAN_DIR, f'07_{metro}_plans.parquet'))
    P = P[(P['limit'].astype(int) == LIMIT) & (P['candidates'].astype(str) == CANDIDATES) & (P['plan'] == 'joint')]
    G7 = pd.read_parquet(os.path.join(J7.TABLE_DIR, f'07_{metro}_grid.parquet'))
    ge = inst['gap_edges']
    rows, plans = [], []

    def add_plan(p, L, kind, res):
        if 'x' not in res:
            return
        for nd in M.cand_node[np.asarray(res['x']) > 0.5]:
            plans.append({'metro': metro, 'p': p, 'L': L, 'plan': kind, 'item': 'school', 'id': str(nd)})
        for gg in M.gaps_built(res['y']):
            plans.append({'metro': metro, 'p': p, 'L': L, 'plan': kind, 'item': 'gap', 'id': str(int(gg))})

    for p, L in BUDGET_POINTS:
        t = P[np.isclose(P['p'].astype(float), p) & np.isclose(P['L'].astype(float), L)]
        nodes = np.array([int(float(x)) for x in t.loc[t['item'] == 'school', 'id']], dtype=np.int64)
        gaps = [int(x) for x in t.loc[t['item'] == 'gap', 'id']]
        edges = ge.loc[ge['gap'].astype(int).isin(gaps), 'edge_id'].values
        fx, fy = M.fix_from_plan(nodes, edges)
        J = cached(metro, f'joint_p{p}_L{L}', lambda: FM.solve(p, L, fix=(fx, fy)))
        R = cached(metro, f'reach_p{p}_L{L}', lambda: FM.solve(p, L, objective='marginalised', start=(fx, fy)))
        if 'x' in R:
            RT = cached(metro, f'reach_total_p{p}_L{L}',
                        lambda: FM.solve(p, L, reach=R['marginalised'] - 0.5, start=(R['x'], R['y'])))
            RTf = cached(metro, f'reach_total_fixed_p{p}_L{L}',
                         lambda: FM.solve(p, L, reach=R['marginalised'] - 0.5, fix=(R['x'], R['y'])))
            if not np.isfinite(RT['children']) or RTf['children'] > RT['children']:
                RT = dict(RTf, bound=RT.get('bound', np.nan))
        else:
            RT = {'children': np.nan, 'marginalised': np.nan, 'bound': np.nan}
        # starting solution of the floor solve: the joint plan or the most-marginalised plan, whichever
        # gains more children when the floor is imposed on its fixed schools and gaps
        starts = {'joint plan': (fx, fy)}
        if 'x' in R:
            starts['most-marginalised plan'] = (R['x'], R['y'])
        fixed = {k: cached(metro, f'floor_fixed_{k.split()[0]}_p{p}_L{L}', lambda s=s: FM.solve(p, L, floor=True, fix=s))
                 for k, s in starts.items()}
        best = max(fixed, key=lambda k: fixed[k]['children'] if np.isfinite(fixed[k]['children']) else -1)
        F = cached(metro, f'floor_p{p}_L{L}', lambda: FM.solve(p, L, floor=True, start=starts[best]))
        if not np.isfinite(F['children']) or fixed[best]['children'] > F['children']:
            F = dict(fixed[best], bound=F.get('bound', np.nan), seconds=F.get('seconds', 0.0))
            F['gap'] = (F['bound'] - F['children']) / max(F['bound'], 1e-9) if np.isfinite(F['bound']) else np.nan
        F['start'] = best
        add_plan(p, L, 'floor', F)
        add_plan(p, L, 'most marginalised', R)
        add_plan(p, L, 'best plan at that reach', RT)
        g7 = G7[(G7['p'] == p) & np.isclose(G7['L'].astype(float), L)]
        joint_bound = float(g7['bound'].iloc[0]) if len(g7) else np.nan
        share = lambda a, b: round(100 * a / b, 2) if b and np.isfinite(a) and b > 0 else np.nan
        cost = J['children'] - F['children']
        rows.append({'metro': metro, 'p': p, 'L': L, 'floor_share_pct': round(100 * phi, 2),
                     'joint_children': round(J['children'], 1),
                     'joint_children_script_07': round(float(g7['joint'].iloc[0]), 1) if len(g7) else np.nan,
                     'joint_bound_script_07': round(joint_bound, 1),
                     'joint_marginalised': round(J['marginalised'], 1),
                     'joint_marginalised_share_pct': share(J['marginalised'], J['children']),
                     'floor_met_by_joint': bool(J['marginalised'] >= phi * J['children'] - 0.5),
                     'floor_children': round(F['children'], 1), 'floor_marginalised': round(F['marginalised'], 1),
                     'floor_marginalised_share_pct': share(F['marginalised'], F['children']),
                     'floor_bound': round(F['bound'], 1),
                     'floor_gap_pct': round(100 * F['gap'], 3) if np.isfinite(F['gap']) else np.nan,
                     'floor_start': F['start'],
                     'cost_of_floor_children': round(cost, 1),
                     'cost_of_floor_pct': share(cost, J['children']),
                     'cost_of_floor_lower': round(max(0.0, J['children'] - F['bound']), 1),
                     'cost_of_floor_upper': round(joint_bound - F['children'], 1),
                     'gain_marginalised_with_floor': round(F['marginalised'] - J['marginalised'], 1),
                     'max_marginalised': round(R['marginalised'], 1),
                     'max_marginalised_bound': round(R['bound'], 1),
                     'max_marginalised_gap_pct': round(100 * R['gap'], 3) if np.isfinite(R.get('gap', np.nan)) else np.nan,
                     'max_marginalised_pct_of_not_covered': share(R['marginalised'], info['marginalised_not_covered']),
                     'max_marginalised_bound_pct_of_not_covered': share(R['bound'], info['marginalised_not_covered']),
                     'children_at_max_marginalised': round(RT['children'], 1),
                     'children_at_max_marginalised_bound': round(RT.get('bound', np.nan), 1),
                     'cost_at_max_marginalised_children': round(J['children'] - RT['children'], 1),
                     'cost_at_max_marginalised_lower': round(max(0.0, J['children'] - RT.get('bound', np.nan)), 1),
                     'seconds': round(sum(x.get('seconds', 0.0) for x in [J, F, R, RT] + list(fixed.values())), 1)})
        log(f'{metro}: p = {p}, L = {L} done; {round((time.time() - t0) / 60, 1)} min')
    M.close()
    out = pd.DataFrame(rows)
    out.to_parquet(os.path.join(J7.TABLE_DIR, f'10_{metro}_floor.parquet'), index=False)
    pd.DataFrame(plans).to_parquet(os.path.join(J7.PLAN_DIR, f'10_{metro}_plans.parquet'), index=False)
    info.update({'metro': metro, 'marginalised_share_pct': round(100 * phi, 2), 'minutes': round((time.time() - t0) / 60, 1)})
    return {'table': out, 'info': info}


def write_report(results, path):
    T = pd.concat([r['table'] for r in results.values()], ignore_index=True) if results else pd.DataFrame()
    I = pd.DataFrame([r['info'] for r in results.values()])
    if len(I):
        I = I[['metro', 'children_not_covered', 'marginalised_not_covered', 'marginalised_share_pct',
               'children_without_degree', 'children_in_no_group', 'groups', 'groups_split', 'children_in_split_groups',
               'max_difference_group_children_vs_blocks', 'minutes']]
    main_cols = ['metro', 'p', 'L', 'floor_share_pct', 'joint_children', 'joint_children_script_07',
                 'joint_marginalised_share_pct', 'floor_children', 'floor_marginalised_share_pct',
                 'cost_of_floor_children', 'cost_of_floor_lower', 'cost_of_floor_upper', 'gain_marginalised_with_floor',
                 'max_marginalised', 'max_marginalised_pct_of_not_covered', 'max_marginalised_bound_pct_of_not_covered',
                 'children_at_max_marginalised', 'cost_at_max_marginalised_children', 'cost_at_max_marginalised_lower']
    lines = ['# 10 Cost of an equity floor for the most marginalised children', '',
             f'written (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}', '',
             '## Settings', '',
             f'- metros: {list(results)}',
             f'- most marginalised: blocks with degree {MARGINALISED}; limit {LIMIT} minutes; capacity {CAPACITY}; candidates {CANDIDATES}',
             f'- groups split by priority before every solve',
             f'- budget points {BUDGET_POINTS}; time limit {TIME_LIMIT} s, by metro {TIME_LIMIT_BY_METRO}; gap {MIP_GAP}; root method {J7.GUROBI_METHOD}, by metro {J7.GUROBI_METHOD_BY_METRO}',
             f'- Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}, '
             f'Gurobi {".".join(str(x) for x in gp.gurobi.version()) if gp is not None else "none"}', '',
             '## Children not covered at baseline and groups split by priority', '',
             'children_in_no_group: children in blocks that no route within the limit reaches; they count in the share of the floor. '
             'groups_split: groups that hold most marginalised and other blocks, each split in two. '
             'max_difference_group_children_vs_blocks: largest difference between the children of a group in notebook 06 and the sum over its blocks.', '',
             md_table(I), '',
             '## Main results', '',
             'floor_share_pct: share of the most marginalised among all children not covered, the floor on their share of the children gained. '
             'joint_children: the joint plan of script 07 in the split model; it should equal joint_children_script_07. '
             'cost_of_floor: children gained by the joint plan minus children gained with the floor, best known plans. '
             'cost_of_floor_lower and cost_of_floor_upper: the interval the bounds allow (joint plan minus bound of the floor solve, at least zero; '
             'bound of the joint solve of script 07 minus the floor plan). '
             'max_marginalised: most marginalised children reached at the same time by the best known plan, with the bound as a share of those not covered. '
             'children_at_max_marginalised: most children gained by any plan that keeps that reach, schools and gaps free; '
             'cost_at_max_marginalised_lower: the joint plan minus the bound of that solve, at least zero.', '',
             md_table(T[main_cols]) if len(T) else '_(empty)_', '',
             '## All columns', '',
             md_table(T), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def missing_inputs(metro):
    need = [os.path.join(J7.INSTANCE_DIR, f'{metro}_T{LIMIT}_{k}.parquet') for k in J7.INSTANCE_PARTS]
    need += [os.path.join(J7.ACCESS_DIR, f'{metro}_block_access.parquet'),
             os.path.join(J7.PLAN_DIR, f'07_{metro}_plans.parquet'), os.path.join(J7.TABLE_DIR, f'07_{metro}_grid.parquet')]
    return [p for p in need if not os.path.exists(p)]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Cost of an equity floor for the most marginalised children.')
    ap.add_argument('--root', default=ROOT, help='folder that holds Data and Results')
    ap.add_argument('--only', nargs='+', default=ONLY, help='metros to process, in order')
    args = ap.parse_args(argv)
    set_paths(args.root)
    for d in (J7.TABLE_DIR, J7.PLAN_DIR, J7.REPORT_DIR, CHECK_DIR):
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
    path = os.path.join(J7.REPORT_DIR, f'report_10_equity_floor_{stamp}.md')
    write_report(results, path)
    log(f'report: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
