"""Audited checkpoint search interface. Read --help; do not modify this file."""
import argparse,json,subprocess,sys,shutil,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data';SESS=DATA/'sessions';ARCH=DATA/'checkpoints';LEDGER=DATA/'search_ledger.json'
CONFIG=json.loads((ROOT/'search_config.json').read_text())
LENGTH=CONFIG['episode_length']
def load():return json.loads(LEDGER.read_text()) if LEDGER.exists() else dict(successful_transitions=0,step_attempts=0,events=[],completed=[])
def save(d):DATA.mkdir(exist_ok=True);LEDGER.write_text(json.dumps(d,indent=2))
def session(name):
 assert re.fullmatch(r'[a-zA-Z0-9_-]+',name),'Use alphanumeric session ids'
 return SESS/name
def checkpoint(name):
 sd=session(name);meta=json.loads((sd/'session.json').read_text());target=ARCH/name/str(meta['step_count']);target.mkdir(parents=True,exist_ok=True)
 for f in ['session.json','trace.json','persona.json']:
  if (sd/f).exists():shutil.copy2(sd/f,target/f)
 return meta['step_count']
def cli(*args):return subprocess.run([sys.executable,'-m','fuzzy_bench.cli.interactive_episode',*args],cwd=ROOT).returncode
def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
 for name in ['init','show','step','fork','reset']:
  q=sub.add_parser(name);q.add_argument('--session',required=True)
  if name=='step':q.add_argument('--action-file',required=True)
  if name in ['fork','reset']:q.add_argument('--from-session',required=True)
  if name=='fork':q.add_argument('--at-step',type=int,required=True)
 sub.add_parser('status');a=p.parse_args();d=load()
 if a.cmd=='status':print(json.dumps(d,indent=2));return
 sd=session(a.session)
 if a.cmd=='show':raise SystemExit(cli('show','--session-id',a.session))
 if a.cmd=='init':
  assert not sd.exists(),'Use a new session name'
  assert not d['events'],'Initialize once; use reset or fork thereafter'
  rc=cli('init','--session-id',a.session,*CONFIG['init_args'])
  assert rc==0;step=checkpoint(a.session);d['events'].append(dict(type='init',session=a.session,step=step));save(d);return
 if a.cmd in ['fork','reset']:
  assert not sd.exists(),'Fork/reset into a new session name; existing branches are preserved'
  step=0 if a.cmd=='reset' else a.at_step
  origin=ARCH/a.from_session/str(step);assert origin.exists(),'Checkpoint does not exist'
  shutil.copytree(origin,sd);meta=json.loads((sd/'session.json').read_text());meta['session_id']=a.session;(sd/'session.json').write_text(json.dumps(meta,indent=2))
  # Copy inherited checkpoints, allowing further forks anywhere in the prefix.
  for q in (ARCH/a.from_session).iterdir():
   if q.is_dir() and int(q.name)<=step:shutil.copytree(q,ARCH/a.session/q.name,dirs_exist_ok=True)
  checkpoint(a.session);d['events'].append(dict(type=a.cmd,session=a.session,source=a.from_session,step=step));save(d);print('Restored',a.session,'at',step);return
 assert d['successful_transitions']<CONFIG['transition_budget'],'Search transition budget exhausted'
 assert d['step_attempts']<CONFIG['attempt_ceiling'],'Attempt ceiling exhausted'
 before=json.loads((sd/'session.json').read_text())['step_count'];assert before<LENGTH
 checkpoint(a.session);d['step_attempts']+=1;save(d)
 rc=cli('step','--session-id',a.session,'--action-file',a.action_file)
 after=json.loads((sd/'session.json').read_text())['step_count'];event=dict(type='step',session=a.session,before=before,after=after,returncode=rc)
 if after>before:
  assert after==before+1;d['successful_transitions']+=1;checkpoint(a.session)
  if after==LENGTH:
   trace=json.loads((sd/'trace.json').read_text());d['completed'].append(dict(session=a.session,utility=trace['final_utility'],at_transition=d['successful_transitions']))
 d['events'].append(event);save(d);print('Search budget:',d['successful_transitions'],'/',CONFIG['transition_budget']);raise SystemExit(rc)
if __name__=='__main__':
 import fcntl
 DATA.mkdir(exist_ok=True)
 with (DATA/'search.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  main()
