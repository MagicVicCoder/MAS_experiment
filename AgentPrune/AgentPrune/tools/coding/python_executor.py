"""Native executor interface using the shared bounded subprocess sandbox."""
import ast,json
from shared_utils.eval.code_sandbox import run_python
from AgentPrune.tools.coding.executor_types import Executor
def get_call_str(statement):
    node=ast.parse(statement).body[0].test
    return ast.unparse(node.left if isinstance(node,ast.Compare) else node)
def get_output(func,assert_statement,timeout=5):
    result=run_python('from typing import *\n'+func+'\nprint(repr('+get_call_str(assert_statement)+'))',timeout)
    return result['stdout'].strip() if result['passed'] else result['result']
def execute_code_get_return(code):
    result=run_python('import json\n'+code+'\nprint("RESULT_JSON="+json.dumps(globals().get("answer")))',10)
    if not result['passed']:return 'Error occurred: '+result['result']
    for line in reversed(result['stdout'].splitlines()):
        if line.startswith('RESULT_JSON='):return json.loads(line[12:])
    return None
class PyExecutor(Executor):
    def execute(self,func,tests,timeout=5,verbose=True):
        passed=[];failed=[];state=[]
        for test in tests:
            result=run_python('from typing import *\n'+func+'\n'+test,timeout)
            state.append(result['passed'])
            if result['passed']:passed.append(test)
            else:failed.append(test+' # '+result['result'])
        return all(state),'Tests passed:\n'+'\n'.join(passed)+'\n\nTests failed:\n'+'\n'.join(failed),tuple(state)
    def evaluate(self,name,func,test,timeout=5):
        return run_python(func+'\n'+test+'\ncheck('+name+')',timeout)['passed']
