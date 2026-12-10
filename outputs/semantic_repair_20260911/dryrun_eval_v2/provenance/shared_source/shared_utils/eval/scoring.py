"""Shared answer scoring. HotpotQA answer EM/F1 matches hotpot_evaluate_v1.py."""
import re, string
from collections import Counter

def normalize_hotpot(text):
    text=''.join(c for c in str(text).lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text).split())

def hotpot_scores(prediction,target):
    p,t=normalize_hotpot(prediction),normalize_hotpot(target)
    em=float(p==t)
    if (p in {'yes','no','noanswer'} or t in {'yes','no','noanswer'}) and p!=t: return {'em':em,'f1':0.0}
    common=sum((Counter(p.split())&Counter(t.split())).values())
    f1=2*common/(len(p.split())+len(t.split())) if common else 0.0
    return {'em':em,'f1':f1}

def score_record(record,raw):
    from shared_utils.eval.adapters.base import extract_prediction,prediction_is_correct
    if record['dataset']=='humaneval_plus':
        # Training code tests must come from an explicitly independent train manifest.
        tests=record.get('training_tests')
        if not tests: raise ValueError('Coding reward requires independent training_tests, not test-set EvalPlus labels')
        from shared_utils.eval.code_sandbox import run_python
        code=extract_prediction('humaneval_plus',raw)
        return float(run_python(code+'\n'+tests)['passed']) if code else 0.0
    prediction=extract_prediction(record['dataset'],raw)
    return float(prediction_is_correct(record['dataset'],prediction,record['target']) or False)
