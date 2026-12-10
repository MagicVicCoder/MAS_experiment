"""Topology factory matching experiments/run_experiment.py (deterministic set ordering)."""
import random, math

def topology(n, mode='Random', density=0.7, seed=42):
    rng=random.Random(seed)
    if mode not in {'Random','Chain','OrderedDAG'}: raise ValueError('Use explicit Random, Chain or OrderedDAG topology')
    order=list(range(n)); rng.shuffle(order); pos={v:k for k,v in enumerate(order)}
    candidates={(i,j) for i in range(n) for j in range(n) if i!=j and pos[i]<pos[j]}
    if mode=='Random':
        edges={(order[k],order[k+1]) for k in range(n-1)}
        target=min(len(candidates),max(n-1,math.ceil(len(candidates)*density)))
        edges.update(rng.sample(sorted(candidates-edges),target-len(edges)))
    elif mode=='OrderedDAG': edges=candidates
    else: edges={(i,i+1) for i in range(n-1)}
    return {'fixed_spatial_masks':[[int((i,j) in edges) for j in range(n)] for i in range(n)],
            'fixed_temporal_masks':[[int(i==j) for j in range(n)] for i in range(n)]}
