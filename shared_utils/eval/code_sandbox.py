"""No-network, read-only runtime sandbox for generated code; fail closed."""
import os, sys, subprocess, shutil
from pathlib import Path

def run_python(code, timeout=5):
    if not shutil.which('bwrap'): raise RuntimeError('bubblewrap is required for generated code')
    # Only runtime and OS libraries are visible. No /data, credentials, home or repository.
    runtime=Path(sys.prefix).resolve()
    args=['bwrap','--die-with-parent','--new-session','--unshare-all','--clearenv',
          '--setenv','PATH','/runtime/bin:/usr/bin','--setenv','HOME','/tmp',
          '--ro-bind',str(runtime),'/runtime','--ro-bind','/usr','/usr',
          '--ro-bind','/lib','/lib','--ro-bind-try','/lib64','/lib64',
          '--proc','/proc','--dev','/dev','--tmpfs','/tmp','--chdir','/tmp',
          '/runtime/bin/python','-I','-c',
          'import resource; resource.setrlimit(resource.RLIMIT_CPU,('+str(max(1,int(timeout)))+','+str(max(2,int(timeout)+1))+')); '
          'resource.setrlimit(resource.RLIMIT_AS,(1073741824,1073741824)); '
          'resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576)); '
          'resource.setrlimit(resource.RLIMIT_NPROC,(16,16)); exec('+repr(code)+')']
    try:
        result=subprocess.run(args,capture_output=True,text=True,timeout=timeout+2,env={})
    except subprocess.TimeoutExpired:
        return {'passed':False,'result':'timed out','stdout':''}
    if result.returncode and ('bwrap:' in result.stderr or 'error while loading shared libraries' in result.stderr):
        raise RuntimeError('Code sandbox unavailable: '+result.stderr[:400])
    return {'passed':result.returncode==0,'result':'passed' if result.returncode==0 else 'failed: '+result.stderr[-2000:],
            'stdout':result.stdout[-2000:]}
