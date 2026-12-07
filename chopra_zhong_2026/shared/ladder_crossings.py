"""Load one mouse's ladder crossings from data/mouse/ladder/ in the form the analysis notebooks use.

The analysis notebooks work on a list of dictionaries, one per crossing, in the order the crossings happened, and
index that list (for example "the first 200 crossings", or "exclude crossing 123"). This function builds the list from
the per-mouse tables, with the fields the analyses use:

    start_time           datetime of the crossing
    cross_start          start of the crossing (ms, on the touch-sensor clock)
    onladder_duration    time on the ladder (ms)
    direction            e.g. 'left_enter', 'right_enter_uturn'
    pred_subtype         gait class: 'trot', 'walk', 'uturn', ...
    is_uturn             1 if the mouse turned back
    num_of_rung_touch    number of rung touches
    key                  identifier of the crossing
    unmixed_touch_0x5A,  rung touches on the left (0x5A) and right (0x5B) rung halves: one list per rung, each a list
    unmixed_touch_0x5B   of (start_ms, end_ms). Present only for each mouse's first 300 crossings, the ones the
                         touch-sequence analyses use; a missing key means the touches were not exported.
"""
import os
from datetime import datetime

import pandas as pd

LADDER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'mouse', 'ladder')


def load_crossings(animal):
    """List of crossing dictionaries for one mouse (animal = 'RCC00052', ...), in the original order."""
    crossing_table = pd.read_csv(os.path.join(LADDER_DIR, 'crossings', f'{animal}.csv'))
    touch_table = pd.read_csv(os.path.join(LADDER_DIR, 'touches', f'{animal}.csv'))
    touches_by_crossing = dict(list(touch_table.groupby('cross_index')))

    crossings = []
    for row in crossing_table.itertuples(index=False):
        crossing = {
            'animal': animal + 'Ladder',
            'key': row.key,
            'start_time': datetime.fromisoformat(row.start_time),
            'cross_start': int(row.cross_start),
            'onladder_duration': int(row.onladder_duration),
            'direction': row.direction,
            'pred_subtype': row.pred_subtype,
            'is_uturn': int(row.is_uturn),
            'num_of_rung_touch': int(row.num_of_rung_touch),
        }
        if row.touches_exported:
            touches = touches_by_crossing.get(row.cross_index, touch_table.iloc[0:0])
            for side, n_rungs in [('0x5A', row.n_rungs_0x5A), ('0x5B', row.n_rungs_0x5B)]:
                per_rung = [[] for _ in range(n_rungs)]
                side_touches = touches[touches['side'] == side]
                for touch in side_touches.itertuples(index=False):
                    per_rung[touch.rung].append((int(touch.start_ms), int(touch.end_ms)))
                crossing['unmixed_touch_' + side] = per_rung
        crossings.append(crossing)
    return crossings
