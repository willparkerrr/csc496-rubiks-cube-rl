"""Offline simulator and saved-results integrity checks; no SB3 needed."""
import csv
from pathlib import Path
from collections import Counter
from simulator import ACTIONS, SOLVED, CubeEnv, move, inverse

assert len(ACTIONS) == 12
for action in ACTIONS:
    state = SOLVED
    for _ in range(4):
        state = move(state, action)
    assert state == SOLVED
    assert move(move(SOLVED, action), inverse(action)) == SOLVED

for depth in range(1, 9):
    env = CubeEnv(scramble_depth=depth, seed=1234)
    for _ in range(200):
        state, scramble = env.reset()
        assert len(scramble) == depth
        assert Counter(state) == Counter(SOLVED)
        assert all(scramble[i] != inverse(scramble[i-1]) for i in range(1,len(scramble)))
        for action in reversed(scramble):
            state = move(state, inverse(action))
        assert state == SOLVED

rows = list(csv.DictReader(open(Path(__file__).parent / 'results/final/results.csv')))
assert len(rows) == 32
assert {row['agent'] for row in rows} == {'Random','Fixed DQN','Depth-1 DQN','Curriculum DQN'}
for row in rows:
    rate=float(row['solve_rate'])
    assert 0<=rate<=100
    assert abs(rate*5-round(rate*5))<1e-6
    assert float(row['avg_return'])<=0.99+1e-6
print('PASS simulator invariants + 32 reported aggregate results')
