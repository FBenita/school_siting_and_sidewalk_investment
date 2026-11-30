"""
Settings and helpers shared by the scripts in this folder.

ROOT is the folder that holds Data and Results. Change it here, or pass --root to any script.
"""
import os
import pickle
import time
from datetime import datetime

import pandas as pd

ROOT = r'C:\Users\L03565094\Dropbox\Francisco\Papers2023\Sidewalks Mexico'
METROS = ['metro_zacatecas_guadalupe', 'metro_oaxaca', 'metro_merida', 'metro_monterrey']


def log_line(msg, path=None):
    # Prints a time-stamped line and, when a path is given, appends it to that file.
    line = f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  {msg}'
    print(line, flush=True)
    if path is not None:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def md_table(df):
    if len(df) == 0:
        return '_(empty)_'
    head = '| ' + ' | '.join(str(c) for c in df.columns) + ' |'
    rule = '| ' + ' | '.join('---' for _ in df.columns) + ' |'
    body = ['| ' + ' | '.join('' if pd.isna(v) else str(v) for v in r) + ' |'
            for r in df.itertuples(index=False, name=None)]
    return '\n'.join([head, rule] + body)


def save_atomic(obj, path, tries=10):
    # Writes to a temporary file and renames it, so that a shutdown during the write never leaves a
    # broken checkpoint. The rename is retried because a sync client may hold the file for a moment.
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    for k in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(1 + k)
    os.replace(tmp, path)


def keep_awake(on):
    # Asks Windows not to sleep while a script runs. Closing the lid can still suspend the computer,
    # depending on the power settings.
    if os.name == 'nt':
        import ctypes
        flags = 0x80000000 | 0x00000001 if on else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
