"""Self-contained 2x2 Rubik's Cube simulator (no cube environment libraries).

State: 24 facelet colors in fixed U,R,F,D,L,B order, 4 facelets per face.
Actions: 12 quarter turns: U,U',R,R',F,F',D,D',L,L',B,B'.
Only use these state transitions for environmental dynamics, not a solver.
"""
from random import Random

FACE_ORDER = ('U', 'R', 'F', 'D', 'L', 'B')
FACE_NORMALS = {'U':(0,1,0),'D':(0,-1,0),'R':(1,0,0),'L':(-1,0,0),'F':(0,0,1),'B':(0,0,-1)}
ACTIONS = tuple(a for f in FACE_ORDER for a in (f, f+"'"))

# Every sticker has (cubie corner coordinate, outward face normal).
# Local facelet ordering is fixed by the nested coordinate loops below.
STICKERS = []
for face in FACE_ORDER:
    n=FACE_NORMALS[face]
    axis=next(i for i,x in enumerate(n) if x)
    free=[i for i in range(3) if i!=axis]
    for a in (-1,1):
        for b in (-1,1):
            p=[0,0,0];p[axis]=n[axis];p[free[0]]=a;p[free[1]]=b
            STICKERS.append((tuple(p),n))
INDEX = {x:i for i,x in enumerate(STICKERS)}
SOLVED = tuple(i//4 for i in range(24))

def rotate(v,axis,sign):
    x,y,z=v
    if axis==0:return (x,-sign*z,sign*y)
    if axis==1:return (sign*z,y,-sign*x)
    return (-sign*y,sign*x,z)

def make_permutation(action):
    face=action[0]
    axis=next(i for i,x in enumerate(FACE_NORMALS[face]) if x)
    side=FACE_NORMALS[face][axis]
    # Bare face turn is clockwise when viewed from outside (right hand -90).
    sign=(-side) if len(action)==1 else side
    perm=list(range(24))
    for i,(p,n) in enumerate(STICKERS):
        if p[axis]==side:
            dest=INDEX[(rotate(p,axis,sign),rotate(n,axis,sign))]
            perm[dest]=i
    return tuple(perm)

PERMS={a:make_permutation(a) for a in ACTIONS}

def move(state, action):
    if action not in PERMS:raise ValueError('Unknown action')
    return tuple(state[i] for i in PERMS[action])

def inverse(a):return a[:-1] if a.endswith("'") else a+"'"

class CubeEnv:
    def __init__(self, scramble_depth=1, max_steps=30, seed=0):
        self.scramble_depth=scramble_depth;self.max_steps=max_steps
        self.rng=Random(seed)
        self.state=SOLVED;self.steps=0
    def reset(self, depth=None):
        depth=self.scramble_depth if depth is None else depth
        self.state=SOLVED;self.steps=0
        scramble=[]
        for _ in range(depth):
            valid=[a for a in ACTIONS if not scramble or a!=inverse(scramble[-1])]
            a=self.rng.choice(valid)
            scramble.append(a)
            self.state=move(self.state,a)
        return self.state,tuple(scramble)
    def step(self,action):
        self.state=move(self.state,action);self.steps+=1
        solved=self.state==SOLVED
        ended=solved or self.steps>=self.max_steps
        reward=(1.0 if solved else 0.0)-0.01
        return self.state,reward,ended,{'solved':solved,'steps':self.steps}

if __name__=='__main__':
    assert len(STICKERS)==24 and len(ACTIONS)==12 and len(set(STICKERS))==24
    assert len(set(PERMS.values()))==12
    assert all(move(move(SOLVED,a),inverse(a))==SOLVED for a in ACTIONS)
    assert all(move(move(move(move(SOLVED,a),a),a),a)==SOLVED for a in ACTIONS)
    r=Random(314)
    for _ in range(1000):
        seq=[r.choice(ACTIONS) for _ in range(r.randint(1,25))]
        state=SOLVED
        for a in seq:state=move(state,a)
        assert sorted(state)==sorted(SOLVED)
        for a in reversed(seq):state=move(state,inverse(a))
        assert state==SOLVED
    env=CubeEnv(scramble_depth=3,seed=42)
    s,seq=env.reset()
    assert s!=SOLVED
    for action in reversed(seq):
        s,reward,ended,info=env.step(inverse(action))
    assert info['solved'] and reward==0.99
    print('PASS: 12 distinct quarter-turn actions')
    print('PASS: all 12 moves invert correctly')
    print('PASS: all 12 moves return to start after four turns')
    print('PASS: 1,000 random scramble/inverse trials')
    print('PASS: episode terminates on solved cube with reward 0.99')
