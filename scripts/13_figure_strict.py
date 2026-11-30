"""
13. Figure of the joint design against independent selection under two treatments of unaudited streets

Draws the figure that compares, for every metropolitan area and budget point, the children gained by
the evaluated joint design (the plan of the joint solve of script 07) minus the children gained by
independent selection (the schools-alone and sidewalk-alone plans of script 07 combined). Both designs
are those chosen in the reference scenario, where streets without a recorded sidewalk status can be
walked. Each difference is shown twice, with those streets walkable (reference, filled circle) and not
walkable (strict, open circle), as evaluated by script 12 on the network of script 09. The designs are
not chosen again in the strict scenario.

Two labels are added at the right of a row. Identical designs: the joint solve returned the same schools
and the same gaps as independent selection. Joint solve gap above 1 per cent: the relative gap of the
joint solve of script 07 exceeds GAP_LABEL_PCT, so the comparison at that budget point is unresolved.

How to run
    python 13_figure_strict.py
    python 13_figure_strict.py --root "D:/another/folder"

Requirements: the packages of requirements.txt. No solver is needed. common.py must be in the same
folder.

Inputs, under ROOT
    Results/tables/12_<metro>_not_audited.parquet   children gained by the joint design and by
                                                    independent selection, reference (broad) and
                                                    strict, from script 12
    Results/tables/07_<metro>_grid.parquet          gap of each joint solve, from script 07
    Results/plans/07_<metro>_plans.parquet          schools and gaps of each plan, from script 07

Outputs, under ROOT
    Results/figures/fig_strict.pdf and fig_strict.png
    Results/reports/report_13_figure_strict_<timestamp>.md with the values drawn and the inputs read
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import ROOT

METROS = {'metro_zacatecas_guadalupe': 'Zacatecas-Guadalupe', 'metro_oaxaca': 'Oaxaca',
          'metro_merida': 'M\u00e9rida', 'metro_monterrey': 'Monterrey'}
BUDGET_POINTS = [(2, 5), (5, 20), (10, 50)]
LIMIT = 15
CANDIDATES = 'two_per_ageb'
GAP_LABEL_PCT = 1.0
X_LIMIT = 800
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42})


def plan_items(P, kind, p, L):
    # Schools (network nodes) and gaps of one plan of script 07.
    t = P[(P['plan'] == kind) & np.isclose(P['p'].astype(float), p) & np.isclose(P['L'].astype(float), L)]
    schools = {int(float(x)) for x in t.loc[t['item'] == 'school', 'id']}
    gaps = {int(float(x)) for x in t.loc[t['item'] == 'gap', 'id']}
    return schools, gaps


def gained(table, kind, p, L, column):
    item = f'{kind} p={p} L={L}, children gained'
    row = table[table['item'] == item]
    if len(row) != 1:
        raise ValueError(f'row "{item}" not found exactly once')
    return float(row[column].iloc[0])


def collect(root):
    tables = os.path.join(root, 'Results', 'tables')
    plans = os.path.join(root, 'Results', 'plans')
    rows, inputs = [], []
    for metro, name in METROS.items():
        paths = {'not_audited': os.path.join(tables, f'12_{metro}_not_audited.parquet'),
                 'grid': os.path.join(tables, f'07_{metro}_grid.parquet'),
                 'plans': os.path.join(plans, f'07_{metro}_plans.parquet')}
        missing = [p for p in paths.values() if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError('missing inputs: ' + '; '.join(missing))
        inputs += list(paths.values())
        NA = pd.read_parquet(paths['not_audited'])
        G = pd.read_parquet(paths['grid'])
        P = pd.read_parquet(paths['plans'])
        P = P[(P['limit'].astype(int) == LIMIT) & (P['candidates'].astype(str) == CANDIDATES)]
        for p, L in BUDGET_POINTS:
            ref = gained(NA, 'joint', p, L, 'broad') - gained(NA, 'union', p, L, 'broad')
            strict = gained(NA, 'joint', p, L, 'strict') - gained(NA, 'union', p, L, 'strict')
            cell = G[(G['p'].astype(int) == p) & np.isclose(G['L'].astype(float), L)]
            gap = float(cell['gap_pct'].iloc[0]) if len(cell) else np.nan
            joint = plan_items(P, 'joint', p, L)
            union = (plan_items(P, 'schools alone', p, 0)[0], plan_items(P, 'sidewalk alone', 0, L)[1])
            identical = joint == union
            if identical and gap > GAP_LABEL_PCT:
                note = 'identical designs, unresolved'
            elif identical:
                note = 'identical designs'
            elif gap > GAP_LABEL_PCT:
                note = f'joint solve gap above {GAP_LABEL_PCT:g}%'
            else:
                note = ''
            rows.append({'metro': metro, 'city': name, 'p': p, 'L': L, 'budget': f'{p} schools, {L} km',
                         'reference': round(ref, 1), 'strict': round(strict, 1), 'joint_gap_pct': gap,
                         'identical_designs': identical, 'label': note})
    return pd.DataFrame(rows), inputs


def draw(D, path_stem):
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    y, pos, city_y = [], 0.0, {}
    for i, r in D.iterrows():
        if i > 0 and D.loc[i - 1, 'city'] != r['city']:
            pos -= 0.8
        y.append(pos)
        city_y.setdefault(r['city'], []).append(pos)
        pos -= 1
    ax.axvline(0, color='black', linewidth=0.9, zorder=1)
    for x in range(-X_LIMIT + 200, X_LIMIT, 200):
        if x != 0:
            ax.axvline(x, color='#d9d9d9', linewidth=0.5, zorder=0)
    for yy, (_, r) in zip(y, D.iterrows()):
        ref, strict = r['reference'], r['strict']
        ax.plot([ref, strict], [yy, yy], color='#8c8c8c', linewidth=1.2, zorder=2)
        ax.scatter([strict], [yy], s=42, facecolor='white', edgecolor='black', linewidth=1.2, zorder=4)
        ax.scatter([ref], [yy], s=42 if ref != strict else 12, color='black', zorder=5)
        if r['label']:
            ax.text(X_LIMIT - 15, yy, r['label'], ha='right', va='center', fontsize=7.5, color='#4d4d4d')
    ax.set_yticks(y)
    ax.set_yticklabels(D['budget'])
    ax.set_xlim(-X_LIMIT, X_LIMIT)
    ax.set_ylim(min(y) - 1.0, 0.9)
    for city, ys in city_y.items():
        ax.text(-X_LIMIT + 15, max(ys) + 0.55, city, ha='left', va='center', fontsize=8.5)
    ax.set_xlabel('Children gained by the evaluated joint design minus children gained by independent selection')
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    handles = [Line2D([], [], marker='o', color='black', lw=0, ms=6, label='Unaudited streets walkable (reference)'),
               Line2D([], [], marker='o', mfc='white', mec='black', lw=0, ms=6,
                      label='Unaudited streets not walkable (strict)')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.text(-X_LIMIT / 2, min(y) - 0.72, 'independent selection ahead', ha='center', fontsize=7.5, color='#4d4d4d')
    ax.text(X_LIMIT / 2, min(y) - 0.72, 'joint design ahead', ha='center', fontsize=7.5, color='#4d4d4d')
    fig.tight_layout()
    fig.savefig(path_stem + '.pdf')
    fig.savefig(path_stem + '.png', dpi=300)
    plt.close(fig)


def md_table(df):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join('---' for _ in cols) + ' |']
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Figure of the joint design against independent selection, '
                                             'reference and strict treatment of unaudited streets.')
    ap.add_argument('--root', default=ROOT, help='folder that holds Data and Results')
    args = ap.parse_args(argv)
    fig_dir = os.path.join(args.root, 'Results', 'figures')
    rep_dir = os.path.join(args.root, 'Results', 'reports')
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)
    D, inputs = collect(args.root)
    over = D[(D['reference'].abs() > X_LIMIT) | (D['strict'].abs() > X_LIMIT)]
    if len(over):
        print(f'warning: {len(over)} values lie beyond the axis limit of {X_LIMIT} children')
    stem = os.path.join(fig_dir, 'fig_strict')
    draw(D, stem)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')
    report = os.path.join(rep_dir, f'report_13_figure_strict_{stamp}.md')
    lines = ['# 13 Joint design against independent selection, reference and strict treatment of unaudited streets', '',
             f'written (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}', '',
             '## Settings', '',
             f'- limit {LIMIT} minutes; candidates {CANDIDATES}; budget points {BUDGET_POINTS}',
             f'- gap above which a row is labelled: {GAP_LABEL_PCT} per cent; axis limit {X_LIMIT} children',
             f'- Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, '
             f'matplotlib {matplotlib.__version__}', '',
             '## Values drawn', '',
             'reference and strict: children gained by the joint design minus children gained by independent '
             'selection, with unaudited streets walkable and not walkable. joint_gap_pct: relative gap of the joint '
             'solve of script 07, in per cent.', '',
             md_table(D.drop(columns=['metro'])), '',
             '## Inputs', ''] + [f'- {p}' for p in inputs] + ['',
             '## Outputs', '', f'- {stem}.pdf', f'- {stem}.png', '']
    with open(report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('figure:', stem + '.pdf')
    print('report:', report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
