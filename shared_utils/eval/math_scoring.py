"""Conservative exact/numeric math scoring; no arbitrary expression evaluation."""
import re
from fractions import Fraction
def extract_answer(text):
    matches=list(re.finditer(r'\\boxed\s*\{',text))
    if matches:
        start=matches[-1].end();depth=1
        for end in range(start,len(text)):
            depth+=(text[end]=='{')-(text[end]=='}')
            if depth==0:return text[start:end].strip()
    found=re.findall(r'(?:final answer|the answer)\s*(?:is|:)\s*(.+)',text,re.I)
    return found[-1].strip().rstrip('.') if found else (text.strip() if '\n' not in text else None)
def normalized(text):
    text=str(text).replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    text=text.replace('\\left','').replace('\\right','').replace('$','').replace('\\,','')
    text=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',text)
    return re.sub(r'\s+','',text).rstrip('.')
def equivalent(p,t):
    if p is None:return False
    p,t=normalized(p),normalized(t)
    if p==t:return True
    def numeric(x):
        x=re.sub(r'\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}',r'\1/\2',x)
        if not re.fullmatch(r'-?\d+(?:\.\d+)?(?:/-?\d+(?:\.\d+)?)?',x):raise ValueError()
        parts=x.split('/');return Fraction(parts[0])/(Fraction(parts[1]) if len(parts)>1 else 1)
    try:return numeric(p)==numeric(t)
    except (ValueError,ZeroDivisionError):return False
