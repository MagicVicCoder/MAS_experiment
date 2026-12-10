"""Native MasRouter tools, executed only in an isolated, network-free runtime."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run_python(code, timeout=5):
    if not shutil.which('bwrap'):
        raise RuntimeError('bubblewrap is required')
    runtime = Path(sys.base_prefix).resolve()
    command = ['bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--clearenv',
               '--ro-bind', str(runtime), '/runtime', '--ro-bind', '/usr', '/usr',
               '--ro-bind', '/lib', '/lib', '--ro-bind-try', '/lib64', '/lib64',
               '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--chdir', '/tmp',
               '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/runtime/bin:/usr/bin',
               '/runtime/bin/python', '-I', '-c',
               'import resource; '
               f'resource.setrlimit(resource.RLIMIT_CPU,({max(1,int(timeout))},{max(2,int(timeout)+1)})); '
               'resource.setrlimit(resource.RLIMIT_AS,(1073741824,1073741824)); '
               'resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576)); '
               'resource.setrlimit(resource.RLIMIT_NPROC,(16,16)); exec(' + repr(code) + ')']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout+2, env={})
    except subprocess.TimeoutExpired:
        return {'passed': False, 'result': 'timed out', 'stdout': ''}
    if result.returncode and ('bwrap:' in result.stderr or 'error while loading shared libraries' in result.stderr):
        raise RuntimeError('Code sandbox unavailable: ' + result.stderr[:400])
    return {'passed': result.returncode == 0,
            'result': 'passed' if result.returncode == 0 else result.stderr[-2000:],
            'stdout': result.stdout[-2000:]}


def execute_code_get_return(code):
    result = run_python(code + '\nprint("EXTRA_ANSWER=" + repr(globals().get("answer")))')
    if not result['passed']:
        return 'Execution failed: ' + result['result']
    return next((line[len('EXTRA_ANSWER='):] for line in reversed(result['stdout'].splitlines())
                 if line.startswith('EXTRA_ANSWER=')), None)


class PyExecutor:
    def execute(self, func, tests, timeout=5, verbose=True):
        results = [run_python('from typing import *\n' + func + '\n' + test, min(timeout, 10))
                   for test in tests]
        state = tuple(result['passed'] for result in results)
        feedback = '\n'.join(f'{test}: {result["result"]}' for test, result in zip(tests, results))
        # No public examples means there is no evidence to bypass generation.
        return bool(tests) and all(state), feedback, state

    def evaluate(self, name, func, test, timeout=5):
        return run_python(func + '\n' + test + '\ncheck(' + name + ')', timeout)['passed']
