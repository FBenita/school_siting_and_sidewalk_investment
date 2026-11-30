"""
07. Joint optimisation of new schools and new sidewalk

For a number of new public primary schools p and a length of new sidewalk L, this script finds the plan
that brings the most children aged 6 to 11 within the walking limit of a public primary school on the
network where sidewalk is required, and compares it with plans for schools alone and sidewalk alone.

How to run
    python 07_joint_optimisation.py
    python 07_joint_optimisation.py --only metro_zacatecas_guadalupe
    python 07_joint_optimisation.py --root "D:/another/folder"

Requirements: the packages of requirements.txt and a Gurobi licence without size limit (a free
academic licence works). The script checks the licence before it starts. common.py must be in the same
folder.

Inputs, under ROOT
    Data/instances/<metro>_T15_*.parquet and <metro>_T30_*.parquet: block groups, options, gap sets,
        gaps, gap edges and schools (notebook 06).
    Data/access/<metro>_edge_times.parquet, <metro>_block_access.parquet, <metro>_facilities.parquet:
        the network and blocks (notebook 04), used to re-time the plans and to read the urban
        marginalisation degree of each block (CONAPO, 2020).

Outputs, under ROOT
    Results/checkpoints/07/<metro>_gurobi_<candidates>_tl<seconds>_gap<gap>/*.pkl: one file per solve.
        A run that stops starts again where it stopped: solves already on disk are read, not solved.
    Results/tables/07_<metro>_<table>.parquet: tables of each metro, written when the metro is done.
    Results/tables/07_<metro>_block_gains.parquet: for every grid plan (joint, and union of separate
        plans), the share of the children of each block not covered at baseline that the plan covers.
    Results/plans/07_<metro>_plans.parquet: schools opened (network node) and gaps built by every plan.
    Results/reports/07_<metro>.md: report of each metro. A metro with this report is skipped on later
        runs; delete the report to process it again.
    Results/reports/report_07_joint_optimisation_<timestamp>.md: report of all metros done so far.
    Results/reports/07_log.txt and 07_gurobi.log: log of every solve and the solver log.

Problem
    Sets. K: groups of blocks not covered at baseline that share the same options (notebook 06), with
    d_k children aged 6 to 11. S: existing public primary schools. J: candidate sites for a new school,
    two per AGEB (the best node on the network where sidewalk is required and the best where all
    streets are usable). G: gaps, maximal runs of street without sidewalk between junctions, with
    length l_g in kilometres. For a group k and a school s, each route from k to s within the limit
    needs a set of gaps P (empty when the route already has sidewalk); the minimal sets are kept.

    Decision variables. x_j = 1 when a new school opens at site j; y_g = 1 when sidewalk is built on
    gap g; z_P in [0, 1], set P of gaps usable; v_ks in [0, 1], share of the children of group k
    assigned to school s (existing or new).

    Objective. Maximise the children who gain a school within the limit, sum_k d_k sum_s v_ks.

    Constraints.
        sum_s v_ks <= 1                            each group is covered at most once;
        v_ks <= sum_{P of pair (k, s)} z_P         a pair is usable only through one of its gap sets,
                                                   for pairs whose routes all need some gap;
        z_P <= y_g for every gap g in P            a gap set is usable only when all its gaps are built;
        v_kj <= x_j                                children go only to opened new schools;
        sum_k d_k v_kj <= Q x_j                    capacity of a new school;
        sum_j x_j <= p                             number of new schools;
        sum_g l_g y_g <= L                         kilometres of new sidewalk;
        x, y binary; z, v between 0 and 1.
    Existing schools have no capacity limit: the national norms size the population a school serves
    on its capacity with two shifts (INIFED, Normas, section 3.3) and enrolment by school is not
    available. A new school takes Q = 276 children, the design capacity of a six-group building with
    one shift (INIFED, Normas, Table 4.2), with 552 children and no limit as brackets. Children may be
    assigned to any school within the limit, not only the nearest.

    The restriction to two sites per AGEB reflects land: a school needs a parcel of at least 2,050 m2
    (INIFED, Normas, Table 4.2), which the model does not choose, so schools are placed at the
    resolution of a neighbourhood. The children lost are measured with all candidate sites.

Solution method
    Each pair (p, L) is a mixed-integer linear programme solved with Gurobi (branch and bound with
    cutting planes), with a time limit of TIME_LIMIT seconds and a relative gap of MIP_GAP. The root
    relaxation is solved by the dual simplex method, and by the primal simplex method in Oaxaca, whose
    joint model is about three times larger and whose dual simplex root does not finish within the time
    limit. The union of the schools-alone and sidewalk-alone plans for p and L is a feasible joint plan
    and is given to each joint solve as its starting solution, so the joint plan never covers fewer
    children than the union. Each solve reports its plan, best bound and gap. No plan covers more than
    the children not covered at baseline, so a bound above that number (a solve stopped before its
    root relaxation is solved) is replaced by it. Because the routes of notebook 06 are a subset of all
    routes, the model value of a plan is at most the children it really covers; the plans at the
    budget points are re-timed on the network with their gaps built.

Plans for one lever, plans for both, and their union
    For every p the script solves schools alone (L = 0), for every L sidewalk alone (p = 0), and for
    every pair the joint plan. The union is the schools-alone plan for p and the sidewalk-alone plan
    for L built together, with the assignment of children solved again. The joint gain decomposes as
    F_J = F_S + F_W + I + C, with I = F_SEP - F_S - F_W and C = F_J - F_SEP, where F_S, F_W, F_SEP and
    F_J are the children gained by schools alone, sidewalk alone, the union and the joint plan. I is
    the interaction of the separate plans, negative when they reach the same children, and C is the
    gain of planning both together.

One budget
    Unit costs are not available. For a cost ratio r, the kilometres of sidewalk that cost as much as
    one school, a budget B in kilometres buys plans with r p + L <= B. For each r and B the report
    gives the best joint plan and the best union of separate plans among the grid plans.

Checks
    At three budget points: the bound of the linear relaxation; the joint plan with all candidate
    sites; with routes from the first three penalty levels only; with a limit of 30 minutes; with
    capacities of 552 children and with no limit; and the coverage of the joint plan and of the union
    re-timed on the network. Each alternative model starts from the main joint plan carried over (new
    schools at the same network nodes, every gap whose edges are all built), which is kept when it
    covers more children than the plan found within the time limit. Schools alone are also solved with
    all candidate sites on the whole grid of p.

Who gains
    For the joint plan and the union at the budget points, children newly covered and new schools are
    counted by the urban marginalisation degree of their AGEB.
"""
import argparse
import gc
import os
import pickle
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from common import ROOT, METROS, log_line, md_table, save_atomic, keep_awake

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp, GRB = None, None                     # checked at start
GRB_ENV = None

# ---------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------
THREADS = 0                                  # Gurobi threads; 0 uses all cores
GUROBI_METHOD = 1                            # root LP by dual simplex
GUROBI_METHOD_BY_METRO = {'metro_oaxaca': 0}  # primal simplex where the dual simplex root does not finish
CURRENT_METRO = None
CANDIDATES = 'two_per_ageb'                  # candidate sites of the main model; 'all' in the checks
ALL_METROS = list(METROS)
ONLY = list(ALL_METROS)                      # metros processed, in this order
LIMIT = 15                                   # minutes, main case
LIMIT_ALT = 30                               # minutes, solved at the budget points
CAPACITY = 276                               # children per new school, main case
CAPACITY_ALT = {'552 children': 552, 'no limit': None}
P_GRID = [0, 1, 2, 5, 10, 20]                # new schools
L_GRID = [0, 1, 2, 5, 10, 20, 50]            # kilometres of new sidewalk
BUDGET_POINTS = [(2, 5), (5, 20), (10, 50)]  # (schools, kilometres) for the checks
R_GRID = [0.5, 1, 2, 5, 10, 20, 50]          # kilometres of sidewalk that cost as much as one school
B_GRID = [5, 10, 20, 50, 100]                # budgets in kilometres
TIME_LIMIT = 600                             # seconds per solve
MIP_GAP = 1e-4
FLAT_KMH = 4.8
RULE_COL = 'no_sidewalk_broad'
GM_ORDER = ['Muy alto', 'Alto', 'Medio', 'Bajo', 'Muy bajo']
TABLES = ['sizes', 'grid', 'budget', 'checks', 'schools_two', 'social', 'social_schools']
BLOCK_TABLE = 'block_gains'                  # share of each block's children gained by each grid plan
INSTANCE_PARTS = ['groups', 'blocks', 'options', 'gapsets', 'gaps', 'gap_edges', 'schools']


def set_paths(root):
    global ROOT, ACCESS_DIR, INSTANCE_DIR, PLAN_DIR, TABLE_DIR, REPORT_DIR, CHECK_DIR, LOG_PATH
    ROOT = root
    ACCESS_DIR = os.path.join(ROOT, 'Data', 'access')
    INSTANCE_DIR = os.path.join(ROOT, 'Data', 'instances')
    PLAN_DIR = os.path.join(ROOT, 'Results', 'plans')
    TABLE_DIR = os.path.join(ROOT, 'Results', 'tables')
    REPORT_DIR = os.path.join(ROOT, 'Results', 'reports')
    CHECK_DIR = os.path.join(ROOT, 'Results', 'checkpoints', '07')
    LOG_PATH = os.path.join(REPORT_DIR, '07_log.txt')


set_paths(ROOT)

# ---------------------------------------------------------------------------------------------------
# Shortest paths
# ---------------------------------------------------------------------------------------------------
def arc_table(u, v, w, keep):
    # Both directions of every kept edge, with the cheapest edge between each ordered pair of nodes.
    idx = np.nonzero(keep)[0]
    arcs = pd.DataFrame({'a': np.concatenate([u[idx], v[idx]]), 'b': np.concatenate([v[idx], u[idx]]),
                         'w': np.concatenate([w[idx], w[idx]]), 'edge': np.concatenate([idx, idx])})
    arcs = arcs[arcs['a'] != arcs['b']].sort_values(['w', 'edge']).drop_duplicates(['a', 'b'])
    return arcs.reset_index(drop=True)


def csr_from(arcs, n):
    return csr_matrix((np.maximum(arcs['w'].values, 1e-9), (arcs['a'].values, arcs['b'].values)), shape=(n, n))


# ---------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------
def pct(a, b):
    return round(100 * float(a) / float(b), 2) if b > 0 else np.nan


def load_instance(prefix):
    names = ['groups', 'blocks', 'options', 'gapsets', 'gaps', 'gap_edges', 'schools']
    return {k: pd.read_parquet(f'{prefix}{k}.parquet') for k in names}


class Model:
    # Joint model of new schools and new sidewalk, for one instance, one candidate set, one set of
    # route levels and one school capacity. Variables, in order: x (open a candidate), y (build a gap),
    # z (a gap set is usable), v (share of the children of a group assigned to a school).

    def __init__(self, inst, candidates='all', max_level=3, capacity=None):
        sc, op = inst['schools'], inst['options']
        keep_s = (sc['kind'] == 'existing') | ((sc['kind'] == 'candidate') & (sc['two_per_ageb'] if candidates == 'two_per_ageb' else True))
        op = op[op['school'].isin(sc.loc[keep_s, 'school']) & (op['level'] <= max_level)]
        gs = inst['gapsets']
        nonempty = set(gs['gapset_id'].unique())
        op = op.assign(empty=~op['gapset_id'].isin(nonempty))
        self.inst = inst
        self.capacity = capacity
        cand = sc.loc[keep_s & (sc['kind'] == 'candidate'), 'school'].values
        self.cand = cand
        self.cand_node = sc.set_index('school')['node'].reindex(cand).values
        pair = op[['group', 'school']].drop_duplicates().reset_index(drop=True)
        pair['pair'] = np.arange(len(pair))
        op = op.merge(pair, on=['group', 'school'])
        free = op.groupby('pair')['empty'].any()
        z_ids = np.unique(op.loc[~op['empty'], 'gapset_id'].values)
        gsz = gs[gs['gapset_id'].isin(z_ids)]
        y_ids = np.unique(gsz['gap'].values)
        nx, ny, nz, nv = len(cand), len(y_ids), len(z_ids), len(pair)
        ox, oy, oz, ov = 0, nx, nx + ny, nx + ny + nz
        self.n = ox + nx + ny + nz + nv
        self.slices = {'x': (ox, nx), 'y': (oy, ny), 'z': (oz, nz), 'v': (ov, nv)}
        self.cand_pos = pd.Series(np.arange(nx), index=cand)
        self.y_ids, self.z_ids, self.pair = y_ids, z_ids, pair
        self.y_edges = inst['gap_edges'][inst['gap_edges']['gap'].isin(y_ids)]
        ypos = pd.Series(np.arange(ny), index=y_ids)
        zpos = pd.Series(np.arange(nz), index=z_ids)
        d_group = inst['groups'].set_index('group')['children']
        dv = d_group.reindex(pair['group']).values
        self.dv = dv
        self.glen_km = inst['gaps'].set_index('gap')['length_m'].reindex(y_ids).values / 1000.0
        rows, cols, vals, ub = [], [], [], []
        r = 0
        # each group is assigned at most once
        g_codes = pd.factorize(pair['group'])[0]
        rows.append(g_codes); cols.append(ov + pair['pair'].values); vals.append(np.ones(nv))
        ng = g_codes.max() + 1 if nv else 0
        ub.append(np.ones(ng)); r += ng
        # a pair needs a usable gap set unless one of its routes needs no gap
        nf = op[~op['empty'] & ~op['pair'].map(free).values]
        nf_pairs = np.unique(nf['pair'].values)
        prow = pd.Series(np.arange(len(nf_pairs)) + r, index=nf_pairs)
        rows.append(prow.values); cols.append(ov + nf_pairs); vals.append(np.ones(len(nf_pairs)))
        rows.append(prow.reindex(nf['pair'].values).values); cols.append(oz + zpos.reindex(nf['gapset_id'].values).values)
        vals.append(-np.ones(len(nf)))
        ub.append(np.zeros(len(nf_pairs))); r += len(nf_pairs)
        # a gap set is usable only when all its gaps are built
        k = len(gsz)
        rr = np.arange(k) + r
        rows += [rr, rr]; cols += [oz + zpos.reindex(gsz['gapset_id'].values).values, oy + ypos.reindex(gsz['gap'].values).values]
        vals += [np.ones(k), -np.ones(k)]
        ub.append(np.zeros(k)); r += k
        # a candidate serves children only when it is opened, up to its capacity
        cp = pair[pair['school'].isin(cand)]
        xc = ox + self.cand_pos.reindex(cp['school'].values).values
        rr = np.arange(len(cp)) + r
        rows += [rr, rr]; cols += [ov + cp['pair'].values, xc]; vals += [np.ones(len(cp)), -np.ones(len(cp))]
        ub.append(np.zeros(len(cp))); r += len(cp)
        if capacity is not None:
            crow = pd.Series(np.arange(nx) + r, index=cand)
            rows += [crow.reindex(cp['school'].values).values, crow.values]
            cols += [ov + cp['pair'].values, ox + np.arange(nx)]
            vals += [dv[cp['pair'].values], -capacity * np.ones(nx)]
            ub.append(np.zeros(nx)); r += nx
        # budgets: number of new schools and kilometres of new sidewalk
        self.row_p, self.row_L = r, r + 1
        rows += [np.full(nx, r), np.full(ny, r + 1)]
        cols += [ox + np.arange(nx), oy + np.arange(ny)]
        vals += [np.ones(nx), self.glen_km]
        ub.append(np.array([0.0, 0.0])); r += 2
        self.A = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, self.n))
        self.ub = np.concatenate(ub)
        self.c = np.zeros(self.n)
        self.c[ov:ov + nv] = -dv
        self.integrality = np.zeros(self.n)
        self.integrality[ox:ox + nx + ny] = 1
        self.size = {'binary_schools': nx, 'binary_gaps': ny, 'gapset_vars': nz, 'assignment_vars': nv,
                     'rows': r, 'nonzeros': int(self.A.nnz)}

    def solve(self, p, L, fix_x=None, fix_y=None, time_limit=600, gap=1e-4, start=None):
        # Plan with at most p new schools and L kilometres of new sidewalk. fix_x and fix_y fix the
        # schools and gaps; start gives the schools and gaps of a known plan as a starting solution.
        return self.cap_bound(self._solve_gurobi(p, L, fix_x, fix_y, time_limit, gap, start))

    def cap_bound(self, out):
        # No plan covers more than all children not covered at baseline, so a solver bound above that
        # number (a solve stopped before its root relaxation) is replaced by it.
        out = dict(out)
        total = float(self.inst['blocks']['children'].sum())
        b, v = out.get('bound', np.nan), out.get('value', np.nan)
        if np.isfinite(v) and (not np.isfinite(b) or b > total):
            out['bound'] = total
            out['gap'] = (total - v) / max(total, 1e-9)
            out['bound_from'] = 'children not covered'
        return out

    def schools_opened(self, x):
        return self.cand[np.asarray(x) > 0.5]

    def gaps_built(self, y):
        return self.y_ids[np.asarray(y) > 0.5]

    def fix_from(self, schools=None, gaps=None):
        # x and y vectors of this model from lists of opened schools and built gaps.
        fx = np.zeros(self.slices['x'][1])
        fy = np.zeros(self.slices['y'][1])
        if schools is not None and len(schools):
            pos = self.cand_pos.reindex(schools).dropna().astype(int).values
            fx[pos] = 1
        if gaps is not None and len(gaps):
            fy[np.isin(self.y_ids, gaps)] = 1
        return fx, fy

    def plan_of(self, res):
        # Network nodes of the opened schools and edge ids of the built sidewalk of a solved plan.
        nodes = self.cand_node[np.asarray(res['x']) > 0.5]
        edges = self.y_edges.loc[self.y_edges['gap'].isin(self.gaps_built(res['y'])), 'edge_id'].values
        return nodes, edges

    def fix_from_plan(self, nodes, edges):
        # x and y vectors of this model for a plan given by school nodes and built edges: a candidate is
        # opened when its node holds a new school, a gap is built when all its edges are built. The result
        # is a feasible plan of this model with no more schools and no more sidewalk than the given plan.
        fx = np.isin(self.cand_node, nodes).astype(float)
        ok = self.y_edges.assign(b=np.isin(self.y_edges['edge_id'].values, edges)).groupby('gap')['b'].all()
        fy = ok.reindex(self.y_ids).fillna(False).values.astype(float)
        return fx, fy

    def _gurobi(self):
        # Gurobi model of this instance, built once and reused for every budget pair.
        if getattr(self, 'grb', None) is None:
            m = gp.Model(env=GRB_ENV)
            vt = np.where(self.integrality > 0, GRB.BINARY, GRB.CONTINUOUS)
            xv = m.addMVar(self.n, lb=0.0, ub=1.0, vtype=vt, obj=self.c)
            m.addMConstr(self.A, xv, GRB.LESS_EQUAL, self.ub)
            m.update()
            V, C = m.getVars(), m.getConstrs()
            ox, nx = self.slices['x']
            oy, ny = self.slices['y']
            self.grb = {'m': m, 'V': V, 'cp': C[self.row_p], 'cL': C[self.row_L],
                        'xs': V[ox:ox + nx], 'ys': V[oy:oy + ny]}
        return self.grb

    def _solve_gurobi(self, p, L, fix_x, fix_y, time_limit, gap, start):
        g = self._gurobi()
        m, xs, ys = g['m'], g['xs'], g['ys']
        g['cp'].RHS, g['cL'].RHS = float(p), float(L) + 1e-9
        fixed = fix_x is not None and fix_y is not None
        if fix_x is not None:
            m.setAttr('LB', xs, [float(a) for a in fix_x]); m.setAttr('UB', xs, [float(a) for a in fix_x])
        if fix_y is not None:
            m.setAttr('LB', ys, [float(a) for a in fix_y]); m.setAttr('UB', ys, [float(a) for a in fix_y])
        if start is not None and not fixed:
            m.setAttr('Start', xs, [float(a) for a in start[0]])
            m.setAttr('Start', ys, [float(a) for a in start[1]])
        m.Params.TimeLimit = float(time_limit)
        m.Params.MIPGap = float(gap)
        m.Params.Method = GUROBI_METHOD_BY_METRO.get(CURRENT_METRO, GUROBI_METHOD)
        t0 = time.time()
        m.optimize()
        out = {'seconds': round(time.time() - t0, 1), 'status': int(m.Status), 'work': float(getattr(m, 'Work', np.nan))}
        if m.SolCount > 0:
            X = np.array(m.getAttr('X', g['V']))
            val = -float(m.ObjVal)
            bound = val if fixed else -float(m.ObjBound)
            if not np.isfinite(bound):
                bound = np.nan
            ox, nx = self.slices['x']
            oy, ny = self.slices['y']
            out.update({'value': val, 'bound': bound,
                        'gap': (bound - val) / max(abs(bound), 1e-9) if np.isfinite(bound) else np.nan,
                        'x': np.round(X[ox:ox + nx]).astype(int), 'y': np.round(X[oy:oy + ny]).astype(int),
                        'v': X[self.slices['v'][0]:]})
        else:
            out.update({'value': np.nan, 'bound': np.nan, 'gap': np.nan})
        # back to a free model for the next solve
        if fix_x is not None:
            m.setAttr('LB', xs, [0.0] * len(xs)); m.setAttr('UB', xs, [1.0] * len(xs))
        if fix_y is not None:
            m.setAttr('LB', ys, [0.0] * len(ys)); m.setAttr('UB', ys, [1.0] * len(ys))
        if start is not None and not fixed:
            m.setAttr('Start', xs + ys, [GRB.UNDEFINED] * (len(xs) + len(ys)))
        return out

    def close(self):
        if getattr(self, 'grb', None) is not None:
            self.grb['m'].dispose()
            self.grb = None

    def lp_bound(self, p, L, time_limit=600):
        # Value of the linear relaxation, an upper bound on the coverage of any plan with budgets p and L.
        g = self._gurobi()
        g['cp'].RHS, g['cL'].RHS = float(p), float(L) + 1e-9
        g['m'].update()
        r = g['m'].relax()
        r.Params.TimeLimit = float(time_limit)
        t0 = time.time()
        r.optimize()
        val = -float(r.ObjVal) if r.Status == GRB.OPTIMAL else np.nan
        out = {'value': val, 'status': int(r.Status), 'seconds': round(time.time() - t0, 1)}
        r.dispose()
        return out

    def coverage_by_group(self, v):
        return pd.Series(v, index=self.pair['group'].values).groupby(level=0).sum().clip(upper=1.0)


def best_within(table, value_col, r, B):
    # Highest value among grid plans whose cost r * p + L fits the budget B, with the plan used.
    t = table[r * table['p'] + table['L'] <= B + 1e-9]
    if len(t) == 0:
        return np.nan, np.nan, np.nan
    k = t[value_col].idxmax()
    return float(t.loc[k, value_col]), int(t.loc[k, 'p']), float(t.loc[k, 'L'])


def retime(E, B, F, inst, limit, schools_new, gaps_new, capacity, flat_kmh, rule_col, batch=64):
    # Children of the uncovered blocks within the limit of a school, on the network with the built gaps
    # and the new schools, along the single path with the smallest average of the walk there and back.
    # New schools take at most capacity children, assigned by a linear programme.
    ids = pd.Index(pd.unique(np.concatenate([E['u'].values, E['v'].values, B['node'].values, F['node'].values])))
    n = len(ids)
    u, v = ids.get_indexer(E['u']), ids.get_indexer(E['v'])
    rt = (E['minutes_u_to_v'].values + E['minutes_v_to_u'].values) / 2.0
    built = np.isin(E['edge_id'].values, inst['gap_edges'].loc[inst['gap_edges']['gap'].isin(gaps_new), 'edge_id'].values)
    usable = ~E[rule_col].values.astype(bool) | built
    G = csr_from(arc_table(u, v, rt, usable), n)
    snap = F.groupby('node')['snap_m'].min()
    src = np.concatenate([ids.get_indexer(snap.index), ids.get_indexer(schools_new)])
    s_conn = np.concatenate([snap.values / 1000.0 / flat_kmh * 60.0, np.zeros(len(schools_new))])
    is_new = np.concatenate([np.zeros(len(snap), bool), np.ones(len(schools_new), bool)])
    ub_ = inst['blocks']
    Bu = B.set_index('CVEGEO').loc[ub_['CVEGEO'].values]
    bnode = ids.get_indexer(Bu['node'].values)
    bconn = Bu['connector_m'].values / 1000.0 / flat_kmh * 60.0
    d = ub_['children'].values.astype(float)
    pairs_b, pairs_s = [], []
    for lo in range(0, len(src), batch):
        dist = dijkstra(G, directed=True, indices=src[lo:lo + batch], limit=limit)[:, bnode]
        tot = dist + s_conn[lo:lo + batch][:, None] + bconn[None, :]
        ss, bb = np.nonzero(tot <= limit + 1e-9)
        pairs_b.append(bb); pairs_s.append(ss + lo)
    pb, ps = np.concatenate(pairs_b), np.concatenate(pairs_s)
    if len(pb) == 0:
        return 0.0
    m = len(pb)
    A1 = csr_matrix((np.ones(m), (pb, np.arange(m))), shape=(len(d), m))
    cons = [LinearConstraint(A1, -np.inf, 1.0)]
    if capacity is not None and is_new.any():
        newk = np.nonzero(is_new[ps])[0]
        code = pd.factorize(ps[newk])[0]
        A2 = csr_matrix((d[pb[newk]], (code, newk)), shape=(code.max() + 1, m))
        cons.append(LinearConstraint(A2, -np.inf, capacity))
    res = milp(-d[pb], bounds=Bounds(0, 1), constraints=cons)
    return -float(res.fun)


# ---------------------------------------------------------------------------------------------------
# Log and checkpoints
# ---------------------------------------------------------------------------------------------------
def log(msg):
    log_line(msg, LOG_PATH)


def pack(sol):
    # The assignment vector is stored by its nonzero entries.
    out = {k: v for k, v in sol.items() if k != 'v'}
    if 'v' in sol:
        v = np.asarray(sol['v'], dtype=float)
        nz = np.nonzero(v > 1e-9)[0]
        out.update({'v_idx': nz.astype(np.int64), 'v_val': v[nz], 'v_len': len(v)})
    return out


def unpack(d):
    d = dict(d)
    if 'v_idx' in d:
        v = np.zeros(d.pop('v_len'))
        v[d.pop('v_idx')] = d.pop('v_val')
        d['v'] = v
    return d


class Store:
    # Solves of one metro, kept on disk under a key.

    def __init__(self, metro):
        self.metro = metro
        self.dir = os.path.join(CHECK_DIR, f'{metro}_gurobi_{CANDIDATES}_tl{TIME_LIMIT}_gap{MIP_GAP:g}')
        os.makedirs(self.dir, exist_ok=True)
        self.seconds = 0.0
        self.loaded = 0
        self.solved = 0

    def get(self, key, fn):
        path = os.path.join(self.dir, key + '.pkl')
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    out = unpack(pickle.load(f))
                self.loaded += 1
                self.seconds += float(out.get('seconds', 0.0))
                return out
            except Exception:
                pass
        out = fn()
        save_atomic(pack(out), path)
        self.solved += 1
        self.seconds += float(out.get('seconds', 0.0))
        gap = out.get('gap', np.nan)
        if out.get('seconds', 0.0) > 1.5 * TIME_LIMIT + 60:
            log(f'{self.metro} {key}: wall time {out["seconds"]:.0f} s is far above the time limit; '
                f'the computer was probably asleep during this solve')
        log(f'{self.metro} {key}: value {out.get("value", np.nan):.1f}'
            + (f', gap {100 * gap:.3f} %' if np.isfinite(gap) else '')
            + f', {out.get("seconds", 0.0):.0f} s'
            + (f', {out["work"]:.1f} work units' if np.isfinite(out.get('work', np.nan)) else '')
            + (f', status {out["status"]}' if 'status' in out else ''))
        return out


# ---------------------------------------------------------------------------------------------------
# One metro
# ---------------------------------------------------------------------------------------------------
def city_report_path(metro):
    return os.path.join(REPORT_DIR, f'07_{metro}.md')


def missing_inputs(metro):
    need = [os.path.join(INSTANCE_DIR, f'{metro}_T{t}_{k}.parquet') for t in (LIMIT, LIMIT_ALT) for k in INSTANCE_PARTS]
    need += [os.path.join(ACCESS_DIR, f'{metro}_{k}.parquet') for k in ('edge_times', 'block_access', 'facilities')]
    return [p for p in need if not os.path.exists(p)]


def run_metro(metro):
    global CURRENT_METRO
    CURRENT_METRO = metro
    t_metro = time.time()
    st = Store(metro)
    R = {k: [] for k in TABLES}
    PLANS = []

    def record(limit, cand, p, L, kind, M, sol):
        if 'x' not in sol:
            return
        sch = M.inst['schools'].set_index('school')
        for s in M.schools_opened(sol['x']):
            PLANS.append({'metro': metro, 'limit': limit, 'capacity': str(CAPACITY), 'candidates': cand, 'p': p, 'L': L,
                          'plan': kind, 'item': 'school', 'id': str(sch.loc[s, 'node'])})
        for g in M.gaps_built(sol['y']):
            PLANS.append({'metro': metro, 'limit': limit, 'capacity': str(CAPACITY), 'candidates': cand, 'p': p, 'L': L,
                          'plan': kind, 'item': 'gap', 'id': str(int(g))})

    def solve(key, Mq, p, L, **kw):
        return Mq.cap_bound(st.get(key, lambda: Mq.solve(p, L, time_limit=TIME_LIMIT, gap=MIP_GAP, **kw)))

    def best_of(tag, Mq, p, L, base_plan):
        # Solver plan of model Mq, or the main joint plan carried into Mq when it covers more children.
        fx, fy = Mq.fix_from_plan(*base_plan)
        r = dict(solve(f'{tag}_p{p}_L{L}', Mq, p, L, start=(fx, fy)), source='solver')
        e = solve(f'{tag}_carried_p{p}_L{L}', Mq, p, L, fix_x=fx, fix_y=fy)
        if np.isfinite(e['value']) and (not np.isfinite(r['value']) or e['value'] > r['value']):
            r = dict(e, bound=r['bound'], status=r['status'], seconds=r['seconds'], source='main joint plan carried over')
        r['gap'] = (r['bound'] - r['value']) / max(r['bound'], 1e-9) if np.isfinite(r['bound']) and np.isfinite(r['value']) else np.nan
        return r

    inst = load_instance(os.path.join(INSTANCE_DIR, f'{metro}_T{LIMIT}_'))
    E = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_edge_times.parquet')).sort_values('edge_id').reset_index(drop=True)
    Bk = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_block_access.parquet'))
    F = pd.read_parquet(os.path.join(ACCESS_DIR, f'{metro}_facilities.parquet'))
    M = Model(inst, CANDIDATES, 3, CAPACITY)
    size_main = {'metro': metro, 'limit': LIMIT, 'model': 'main (two per AGEB)' if CANDIDATES == 'two_per_ageb' else 'main', **M.size}
    R['sizes'].append(size_main)
    unc = float(inst['blocks']['children'].sum())
    log(f'{metro}: main model {M.size}')

    # grid of plans
    S, W, Jt, U = {}, {}, {}, {}
    for p in P_GRID:
        S[p] = solve(f'main_p{p}_L0', M, p, 0)
        record(LIMIT, CANDIDATES, p, 0, 'schools alone', M, S[p])
    for L in L_GRID:
        W[L] = solve(f'main_p0_L{L}', M, 0, L)
        record(LIMIT, CANDIDATES, 0, L, 'sidewalk alone', M, W[L])
    for p in P_GRID:
        for L in L_GRID:
            if p == 0 or L == 0:
                Jt[(p, L)] = dict(S[p] if L == 0 else W[L], source='solver')
                U[(p, L)] = Jt[(p, L)]
                continue
            U[(p, L)] = solve(f'main_union_p{p}_L{L}', M, p, L, fix_x=S[p]['x'], fix_y=W[L]['y'])
            j = dict(solve(f'main_p{p}_L{L}', M, p, L, start=(S[p]['x'], W[L]['y'])), source='solver')
            if not np.isfinite(j['value']) or U[(p, L)]['value'] > j['value']:
                bound = j['bound'] if np.isfinite(j['bound']) else np.nan
                j = dict(U[(p, L)], bound=bound, source='union of separate plans', seconds=j['seconds'], status=j['status'], work=j.get('work', np.nan))
                j['gap'] = (bound - j['value']) / max(bound, 1e-9) if np.isfinite(bound) else np.nan
            Jt[(p, L)] = j
            record(LIMIT, CANDIDATES, p, L, 'joint', M, Jt[(p, L)])
        log(f'{metro}: grid row p = {p} done, {round((time.time() - t_metro) / 60, 1)} min in this run')
    rows = []
    for (p, L), j in Jt.items():
        fs, fw, fu, fj = S[p]['value'], W[L]['value'], U[(p, L)]['value'], j['value']
        rows.append({'metro': metro, 'p': p, 'L': L, 'joint': round(fj, 1), 'bound': round(j['bound'], 1),
                     'gap_pct': round(100 * j['gap'], 3), 'seconds': j['seconds'], 'work_units': round(float(j.get('work', np.nan)), 1), 'joint_plan_from': j.get('source', 'solver'),
                     'schools_alone': round(fs, 1), 'sidewalk_alone': round(fw, 1), 'union': round(fu, 1),
                     'interaction_I': round(fu - fs - fw, 1), 'planning_together_C': round(fj - fu, 1),
                     'pct_of_uncovered_joint': pct(fj, unc), 'pct_of_uncovered_union': pct(fu, unc),
                     'km_built_joint': round(float(M.glen_km[j['y'] > 0].sum()), 2) if 'y' in j else np.nan,
                     'schools_joint': int(j['x'].sum()) if 'x' in j else np.nan})
    R['grid'] = rows
    G = pd.DataFrame(rows)

    # share of the children of each block gained by every grid plan, for the analysis of who gains
    blk = inst['blocks'][['CVEGEO', 'group', 'children']].reset_index(drop=True)
    parts = []
    for (p, L), j in Jt.items():
        plans_g = [('joint', j)] + ([('union of separate plans', U[(p, L)])] if p > 0 and L > 0 else [])
        for plan, sol in plans_g:
            if 'v' not in sol:
                continue
            cov = M.coverage_by_group(sol['v']).reindex(blk['group']).fillna(0.0).values
            parts.append(pd.DataFrame({'metro': metro, 'p': p, 'L': L, 'plan': plan, 'CVEGEO': blk['CVEGEO'].values,
                                       'children': blk['children'].values, 'share_gained': cov.astype('float32')}))
    BG = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # one budget
    for r in R_GRID:
        for Bud in B_GRID:
            vj, pj, lj = best_within(G, 'joint', r, Bud)
            vu, pu, lu = best_within(G, 'union', r, Bud)
            R['budget'].append({'metro': metro, 'km_per_school': r, 'budget_km': Bud,
                                'joint': vj, 'joint_p': pj, 'joint_L': lj,
                                'best_separate': vu, 'separate_p': pu, 'separate_L': lu,
                                'gain_of_joint': round(vj - vu, 1) if np.isfinite(vj) else np.nan,
                                'gain_pct_of_separate': pct(vj - vu, vu) if np.isfinite(vu) and vu > 0 else np.nan})

    # checks at the budget points
    M_full = Model(inst, 'all', 3, CAPACITY)
    M_lev = Model(inst, CANDIDATES, 2, CAPACITY)
    R['sizes'].append({'metro': metro, 'limit': LIMIT, 'model': 'all candidates', **M_full.size})
    R['sizes'].append({'metro': metro, 'limit': LIMIT, 'model': 'route levels 0 to 2', **M_lev.size})
    for p in P_GRID:
        sf = solve(f'full_p{p}_L0', M_full, p, 0, start=(M_full.fix_from_plan(*M.plan_of(S[p]))[0], np.zeros(M_full.slices['y'][1])))
        R['schools_two'].append({'metro': metro, 'p': p, 'all_candidates': round(sf['value'], 1),
                                 'gap_pct_all_candidates': round(100 * sf['gap'], 3) if np.isfinite(sf['gap']) else np.nan,
                                 'two_per_ageb': round(S[p]['value'], 1),
                                 'pct_lost': pct(sf['value'] - S[p]['value'], sf['value']) if sf['value'] > 0 else np.nan})
    inst_alt = load_instance(os.path.join(INSTANCE_DIR, f'{metro}_T{LIMIT_ALT}_'))
    M_alt = Model(inst_alt, CANDIDATES, 3, CAPACITY)
    R['sizes'].append({'metro': metro, 'limit': LIMIT_ALT, 'model': 'main', **M_alt.size})
    caps = {name: Model(inst, CANDIDATES, 3, q) for name, q in CAPACITY_ALT.items()}
    cap_tag = {name: 'cap' + ('none' if q is None else str(q)) for name, q in CAPACITY_ALT.items()}
    log(f'{metro}: check models built')
    sch = inst['schools'].set_index('school')
    gm = Bk.set_index('CVEGEO')['GM_2020']
    gm_ageb = Bk.drop_duplicates('AGEB_KEY').set_index('AGEB_KEY')['GM_2020']
    for p, L in BUDGET_POINTS:
        if (p, L) in Jt:
            j = Jt[(p, L)]
        else:
            j = dict(solve(f'main_p{p}_L{L}', M, p, L), source='solver')
        row = {'metro': metro, 'p': p, 'L': L, 'joint': round(j['value'], 1), 'gap_pct': round(100 * j['gap'], 3)}
        row['lp_bound'] = round(st.get(f'main_lp_p{p}_L{L}', lambda: M.lp_bound(p, L, time_limit=TIME_LIMIT))['value'], 1)
        base = M.plan_of(j)
        checks = [('all_candidates', 'full', M_full), ('levels_0_to_2', 'lev2', M_lev), (f'{LIMIT_ALT}_min', f'T{LIMIT_ALT}', M_alt)] + \
                 [(f'capacity_{k}', cap_tag[k], q) for k, q in caps.items()]
        for label, tag, Mq in checks:
            sol = best_of(tag, Mq, p, L, base)
            row[f'joint_{label}'] = round(sol['value'], 1)
            row[f'gap_pct_{label}'] = round(100 * sol['gap'], 3) if np.isfinite(sol['gap']) else np.nan
            row[f'from_{label}'] = sol['source']
            if Mq is M_alt:
                record(LIMIT_ALT, CANDIDATES, p, L, 'joint', M_alt, sol)
        new_nodes = sch.loc[M.schools_opened(j['x']), 'node'].values
        gaps_j = M.gaps_built(j['y'])
        u_nodes = sch.loc[M.schools_opened(S[p]['x']), 'node'].values
        gaps_u = M.gaps_built(W[L]['y'])

        def timed(fn):
            t0 = time.time()
            return {'value': fn(), 'seconds': round(time.time() - t0, 1)}

        row['joint_retimed'] = round(st.get(f'retime_joint_p{p}_L{L}', lambda: timed(
            lambda: retime(E, Bk, F, inst, LIMIT, new_nodes, gaps_j, CAPACITY, FLAT_KMH, RULE_COL)))['value'], 1)
        row['union_retimed'] = round(st.get(f'retime_union_p{p}_L{L}', lambda: timed(
            lambda: retime(E, Bk, F, inst, LIMIT, u_nodes, gaps_u, CAPACITY, FLAT_KMH, RULE_COL)))['value'], 1)
        row['union'] = round(U[(p, L)]['value'], 1) if (p, L) in U else np.nan
        R['checks'].append(row)

        # who gains, by marginalisation degree of the AGEB
        blk = inst['blocks'].assign(GM=lambda t: gm.reindex(t['CVEGEO']).fillna('no index').values)
        plans_v = [('joint', j)] + ([('union of separate plans', U[(p, L)])] if (p, L) in U else [])
        for plan, sol in plans_v:
            cov = M.coverage_by_group(sol['v'])
            blk['gain'] = blk['children'] * cov.reindex(blk['group']).fillna(0.0).values
            for g_ in GM_ORDER + ['no index']:
                t = blk[blk['GM'] == g_]
                if t['children'].sum() == 0:
                    continue
                R['social'].append({'metro': metro, 'p': p, 'L': L, 'plan': plan, 'degree': g_,
                                    'children_not_covered': int(t['children'].sum()),
                                    'children_gained': round(float(t['gain'].sum()), 1),
                                    'pct_of_degree_gained': pct(t['gain'].sum(), t['children'].sum()),
                                    'pct_of_all_gains': pct(t['gain'].sum(), blk['gain'].sum())})
        for plan, xs in [('joint', j['x']), ('schools alone', S[p]['x'])]:
            ag = sch.loc[M.schools_opened(xs), 'AGEB_KEY']
            deg = gm_ageb.reindex(ag.values).fillna('no index')
            for g_, k in deg.value_counts().items():
                R['social_schools'].append({'metro': metro, 'p': p, 'L': L, 'plan': plan, 'degree': g_, 'new_schools': int(k)})
        log(f'{metro}: budget point p = {p}, L = {L} done')

    size_main['solver_minutes'] = round(st.seconds / 60, 1)
    size_main['solves_read_from_checkpoints'] = st.loaded
    size_main['solves_run'] = st.solved

    # outputs of this metro
    for k in TABLES:
        pd.DataFrame(R[k]).to_parquet(os.path.join(TABLE_DIR, f'07_{metro}_{k}.parquet'), index=False)
    BG.to_parquet(os.path.join(TABLE_DIR, f'07_{metro}_{BLOCK_TABLE}.parquet'), index=False)
    pd.DataFrame(PLANS, columns=['metro', 'limit', 'capacity', 'candidates', 'p', 'L', 'plan', 'item', 'id']).to_parquet(
        os.path.join(PLAN_DIR, f'07_{metro}_plans.parquet'), index=False)
    write_report([metro], city_report_path(metro))
    log(f'{metro}: done, {round((time.time() - t_metro) / 60, 1)} min in this run, '
        f'{st.solved} solves run, {st.loaded} read from checkpoints')
    for Mq in [M, M_full, M_lev, M_alt] + list(caps.values()):
        Mq.close()
    del M, M_full, M_lev, M_alt, caps, inst, inst_alt, E, Bk, F
    gc.collect()


# ---------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------
SECTIONS = [
    ('Model size', 'sizes',
     'Binary variables for candidate schools and gaps, continuous variables for gap sets and assignments. '
     'solver_minutes is the time of all solves of the metro, including those read from checkpoints.'),
    ('Grid of plans', 'grid',
     f'Children gained among those not covered, {LIMIT} minutes, capacity {CAPACITY}. Bound and gap of the joint solve '
     '(a bound above all children not covered is replaced by that number); seconds is wall-clock time and '
     'work_units the deterministic work of the solver. joint_plan_from says whether the joint plan is the solver plan or the union. '
     'Union: schools-alone plan for p and sidewalk-alone plan for L built together. I = union - schools alone - sidewalk alone. C = joint - union.'),
    ('One budget', 'budget',
     'Best grid plan with km_per_school * p + L at most the budget, for the joint model and for unions of separate plans.'),
    ('Checks at the budget points', 'checks',
     'LP bound of the main joint model. Joint plan with all candidate sites, with routes of penalty levels 0 to 2, '
     f'at {LIMIT_ALT} minutes and with other capacities, each with its gap. In each of these models the main joint plan is carried over '
     '(schools at the same nodes, gaps whose edges are all built) and kept when it covers more than the solver plan; from_ says which plan is reported. '
     'A gap near 50 per cent or more means the solve stopped before its root relaxation, so its bound is the number of children not covered. '
     'Joint and union re-timed on the network with their gaps built.'),
    ('Schools alone with all candidates and with two per AGEB', 'schools_two',
     'Children gained by schools alone with all candidate sites (started from the two-per-AGEB plan, with its gap) and with two per AGEB.'),
    ('Children gained by marginalisation degree', 'social', 'Degree of the AGEB of each block.'),
    ('New schools by marginalisation degree', 'social_schools', 'Degree of the AGEB of the candidate.'),
]


def read_table(metro, key):
    path = os.path.join(TABLE_DIR, f'07_{metro}_{key}.parquet')
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


def write_report(metros, path):
    lines = ['# 07 Joint optimisation of new schools and new sidewalk', '',
             f'written (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}', '',
             '## Settings', '',
             f'- metros: {metros}',
             f'- limit {LIMIT} minutes, alternative {LIMIT_ALT}; capacity {CAPACITY}, alternatives {CAPACITY_ALT}',
             f'- candidate sites of the main model: {CANDIDATES}',
             f'- schools {P_GRID}; kilometres {L_GRID}; budget points {BUDGET_POINTS}',
             f'- km per school {R_GRID}; budgets {B_GRID} km',
             f'- solver {solver_name()}; root LP method {GUROBI_METHOD} (1 dual simplex), by metro {GUROBI_METHOD_BY_METRO} (0 primal simplex)',
             f'- time limit {TIME_LIMIT} s per solve, relative gap {MIP_GAP}',
             f'- Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}', '']
    for title, key, note in SECTIONS:
        parts = [read_table(m, key) for m in metros]
        parts = [t for t in parts if len(t)]
        T = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        lines += [f'## {title}', '', note, '', md_table(T), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


# ---------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------
def solver_name():
    v = gp.gurobi.version()
    return f'Gurobi {v[0]}.{v[1]}.{v[2]}, threads {THREADS if THREADS else "all"}'


def start_gurobi():
    # Opens the Gurobi environment and checks that the licence has no size limit, with a model
    # larger than the size-limited licence that comes with pip.
    global GRB_ENV
    if gp is None:
        log('stopped: gurobipy is not installed (py -m pip install gurobipy)')
        return False
    try:
        env = gp.Env(empty=True)
        env.setParam('OutputFlag', 1)
        env.setParam('LogToConsole', 0)
        env.setParam('LogFile', os.path.join(REPORT_DIR, '07_gurobi.log'))
        env.setParam('Threads', THREADS)
        env.setParam('Method', GUROBI_METHOD)
        env.start()
        m = gp.Model(env=env)
        z = m.addMVar(3000, lb=0.0, ub=1.0, obj=-1.0)
        m.addConstr(z.sum() <= 10)
        m.optimize()
        ok = m.Status == GRB.OPTIMAL
        m.dispose()
    except gp.GurobiError as e:
        log(f'stopped: Gurobi licence problem: {e}')
        return False
    if not ok:
        log('stopped: Gurobi licence test model did not solve')
        return False
    GRB_ENV = env
    log(f'Gurobi licence checked; {solver_name()}')
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description='Joint optimisation of new schools and new sidewalk.')
    ap.add_argument('--root', default=ROOT, help='folder that holds Data and Results')
    ap.add_argument('--only', nargs='+', default=ONLY, help='metros to process, in order')
    args = ap.parse_args(argv)
    set_paths(args.root)
    for d in (PLAN_DIR, TABLE_DIR, REPORT_DIR, CHECK_DIR):
        os.makedirs(d, exist_ok=True)
    log(f'start; root {ROOT}; metros {args.only}; SciPy {scipy.__version__}')
    if not start_gurobi():
        return 1
    missing = {m: missing_inputs(m) for m in args.only}
    missing = {m: v for m, v in missing.items() if v}
    if missing:
        for m, v in missing.items():
            for p_ in v:
                log(f'missing input for {m}: {p_}')
        log('stopped: copy the missing files and run again')
        return 1
    keep_awake(True)
    for metro in args.only:
        if os.path.exists(city_report_path(metro)):
            log(f'{metro}: already done ({city_report_path(metro)}); skipped')
            continue
        run_metro(metro)
    keep_awake(False)
    done = [m for m in ALL_METROS if os.path.exists(city_report_path(m))]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')
    path = os.path.join(REPORT_DIR, f'report_07_joint_optimisation_{stamp}.md')
    write_report(done, path)
    log(f'report of all metros done so far: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
