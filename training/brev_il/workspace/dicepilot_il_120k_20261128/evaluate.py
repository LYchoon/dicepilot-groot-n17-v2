"""Original BC flow inference, four steps and eight executed actions, no Gaussian."""
from pathlib import Path
import sys
sys.path.insert(0, '/rl/bc15000')
source = Path('/rl/bc15000/evaluate.py').read_text()
old = 'work = Path(__file__).resolve().parent'
assert source.count(old) == 1
source = source.replace(old, 'work = args.root')
source=source.replace('score = evaluate(action,rpc,work,args.step)', '''if args.smoke:
    import validation50
    full_schedule=validation50.schedule
    validation50.schedule=lambda rows: full_schedule(rows)[:4]
    work=work/'mini_eval'
    work.mkdir(exist_ok=True)
score = evaluate(action,rpc,work,args.step)''')
old = 'str(work / "remote-env.sock")'
assert source.count(old) == 1
source = source.replace(old, '"/rl/ppo_reward_v2_20261128/run/env.sock"')
old = 'conn = Client("/rl/ppo_reward_v2_20261128/run/env.sock",family="AF_UNIX")'
assert source.count(old) == 1
source = source.replace(old, '''import signal
def connection_timeout(signum, frame):
    raise TimeoutError("Simulator connect exceeded 240 seconds")
previous_handler = signal.signal(signal.SIGALRM, connection_timeout)
signal.alarm(240)
try:
    conn = Client("/rl/ppo_reward_v2_20261128/run/env.sock",family="AF_UNIX")
finally:
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous_handler)''')
exec(compile(source, '/rl/bc15000/evaluate.py', 'exec'), {'__name__':'__main__', '__file__':'/il/evaluate.py'})
