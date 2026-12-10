"""Run pinned EvalPlus base+plus checks inside a network-free filesystem sandbox."""
from pathlib import Path
import subprocess,sys,json,os
R=Path(__file__).resolve().parents[3]
def main():
 dest=Path(sys.argv[1]).resolve();venv=R/'outputs/ready_20260915/scorer_env';runtime=R/'DyLAN/.conda_env'
 script=R/'shared_utils/eval/scripts/evalplus_worker.py';data=R/'outputs/ready_20260915/data/HumanEvalPlus-v0.1.10.jsonl.gz'
 cmd=['bwrap','--die-with-parent','--new-session','--unshare-all','--clearenv','--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind-try','/lib64','/lib64','--ro-bind',str(venv),str(venv),'--ro-bind',str(runtime),str(runtime),'--ro-bind',str(script),'/scorer.py','--ro-bind',str(data),'/dataset.jsonl.gz','--ro-bind',str(dest/'code_score_input.json'),'/input.json','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--chdir','/tmp','--setenv','HOME','/tmp','--setenv','XDG_CACHE_HOME','/tmp/cache','--setenv','HUMANEVAL_OVERRIDE_PATH','/dataset.jsonl.gz','--setenv','OMP_NUM_THREADS','1','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','PATH',str(venv/'bin')+':/usr/bin',str(venv/'bin/python'),'-I','/scorer.py']
 result=subprocess.run(cmd,capture_output=True,text=True,timeout=600,check=True,env={})
 print(result.stdout);print(result.stderr,file=sys.stderr)
 score=json.loads(next(l[len('SCORE_JSON='):] for l in reversed(result.stdout.splitlines()) if l.startswith('SCORE_JSON=')))
 (dest/'code_score.json').write_text(json.dumps(score,indent=2))
if __name__=='__main__':main()
