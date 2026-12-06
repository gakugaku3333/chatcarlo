import subprocess,sys,time,json,os,signal
from pathlib import Path
here=Path(__file__).resolve().parent;GPU=sys.argv[1];SES='c3trial-'+GPU.lower();REM='/content/c3trial';sha=(here/'c3trial.sha').read_text().strip()
log=open(here/f'launch_{GPU}.log','a')
def say(*a):print(time.strftime('%H:%M:%S'),*a,file=log,flush=True)
def cli(args,code=None,timeout=180,retry=3):
    for i in range(retry):
        p=subprocess.Popen(['colab',*args],stdin=subprocess.PIPE if code is not None else subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
        try:
            out,_=p.communicate(code,timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait();say('timeout',args[:1]);out=None
        if out is not None:
            if 'To authorize colab-cli' in out or 'EOF when reading a line' in out:raise RuntimeError('colab auth needed')
            if p.returncode==0:return out
            say('rc',p.returncode,args[:1],out[-500:])
        time.sleep(10)
    raise RuntimeError('colab call failed: '+' '.join(args[:1]))
try:
    if os.environ.get('C3_RESUME')!='1':
        try:cli(['new','-s',SES,'--gpu',GPU],timeout=300,retry=1);say('new ok')
        except RuntimeError:cli(['exec','-s',SES],"print('ALIVE')");say('new ambiguous, alive')
        cli(['exec','-s',SES],f"import pathlib;pathlib.Path('{REM}').mkdir(parents=True,exist_ok=True);print('MK')")
        cli(['upload','-s',SES,str(here/'c3trial.tgz'),f'{REM}/c3trial.tgz'],timeout=600);say('uploaded')
        boot=f"""import subprocess,hashlib,pathlib,sys
b=pathlib.Path('{REM}')
assert hashlib.sha256((b/'c3trial.tgz').read_bytes()).hexdigest()=='{sha}','sha'
if not (b/'worker.pid').exists():
    cmd=("cd {REM} && tar xzf c3trial.tgz && nvidia-smi > gpu.txt 2>&1; C3_VARIANTS=old,prod,c3,c3x2,stk4,hit1,lowmem,all python worker.py {REM} cuda 500000,100000 3"
         +"; mkdir -p p_old && C3_OUT=p_old C3_VARIANTS=old timeout 900 ncu --set full --target-processes all --kernel-name g2_histories_kernel --launch-count 1 --force-overwrite --export prof_old --csv --page raw --log-file prof_old.csv python worker.py {REM} cuda 100000 0 > prof_old.out 2>&1 ; mkdir -p p_prod && C3_OUT=p_prod C3_VARIANTS=prod timeout 900 ncu --set full --target-processes all --kernel-name g2_histories_kernel --launch-count 1 --force-overwrite --export prof_prod --csv --page raw --log-file prof_prod.csv python worker.py {REM} cuda 100000 0 > prof_prod.out 2>&1 ; mkdir -p p_lowmem && C3_OUT=p_lowmem C3_VARIANTS=lowmem timeout 900 ncu --set full --target-processes all --kernel-name g2_histories_kernel --launch-count 1 --force-overwrite --export prof_lowmem --csv --page raw --log-file prof_lowmem.csv python worker.py {REM} cuda 100000 0 > prof_lowmem.out 2>&1 ; mkdir -p p_all && C3_OUT=p_all C3_VARIANTS=all timeout 900 ncu --set full --target-processes all --kernel-name g2_histories_kernel --launch-count 1 --force-overwrite --export prof_all --csv --page raw --log-file prof_all.csv python worker.py {REM} cuda 100000 0 > prof_all.out 2>&1"
         +"; tar czf out.tgz results.json gpu.txt worker.log prof_*.csv prof_*.out prof_*.ncu-rep; echo ok > ALLDONE")
    p=subprocess.Popen(['bash','-c',cmd],stdout=open(b/'worker.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
    (b/'worker.pid').write_text(str(p.pid))
print('LAUNCHED')"""
        out=cli(['exec','-s',SES],boot,retry=1);say('boot',out.strip()[-200:])
        if 'LAUNCHED' not in out:raise RuntimeError('not launched')
    t0=time.time()
    while True:
        time.sleep(60)
        st=cli(['exec','-s',SES],f"""import pathlib,os
b=pathlib.Path('{REM}');pid=int((b/'worker.pid').read_text())
alive=os.path.exists(f'/proc/{{pid}}') and open(f'/proc/{{pid}}/stat').read().rsplit(')',1)[1].split()[0]!='Z'
print('C3_STATE='+('DONE' if (b/'ALLDONE').exists() else ('RUNNING' if alive else 'DEAD')));print((b/'worker.log').read_text(errors='replace')[-800:] if (b/'worker.log').exists() else '')""")
        say('poll',st.strip()[:300].replace('\n',' | '))
        state=next((x.split('=',1)[1].strip() for x in st.splitlines() if x.startswith('C3_STATE=')),'UNKNOWN')
        if state in ('DONE','DEAD') or time.time()-t0>2400:break
    for f in ('out.tgz','results.json','worker.log','gpu.txt'):
        try:cli(['download','-s',SES,f'{REM}/{f}',str(here/(f'remote_{GPU}_'+f))],timeout=300);say('got',f)
        except RuntimeError as ex:say('download fail',f,ex)
    say('final state',state)
finally:
    for i in range(3):
        try:cli(['stop','-s',SES],timeout=120,retry=1);say('stopped');break
        except RuntimeError:time.sleep(20)
