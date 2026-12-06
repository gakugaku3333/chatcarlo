"""Prepare a trial_launch payload locally or judge it on one T4 session."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

import mp_cpu as cpu
from chatcarlo.gpu import bundle, core, g2_core, therapy, seed_core
from chatcarlo.gpu.source_host import sample_source_photons

HERE = Path(__file__).resolve().parent
SPEED = (('g2b',500_000),('g2b',100_000),('g4',100_000))
STATISTICS_LIMIT = 30*60
EPS_SEM = .005
# Rare quantities (user decision 2026-12-06, after the first T4 run stopped on escape/1 = 0):
# a quantity whose final pilot relative SEM exceeds RARE_SEM, or that the pilot never observed,
# is excluded from batch sizing and from the 0.5% rule; it keeps the z test when observed.
RARE_SEM = .02
# The 2-batch pilot SEM is noisy: run 2 (escape/7 at 0.515%) showed sizing to exactly 0.5% fails.
SIZE_MARGIN = 2.


def prepare(path):
    path.mkdir(parents=True,exist_ok=False)
    inputs = cpu.build_inputs(path/'bundles')
    for name in ('mp_cpu.py','mp_t4.py','mp_rays.json'):
        shutil.copy2(HERE/name,path/name)
    for name in ('seeds.json','quantities.json'):
        shutil.copy2(HERE/'mp_run'/name,path/name)
    shutil.copytree(cpu.ROOT/'chatcarlo',path/'chatcarlo',
                    ignore=shutil.ignore_patterns('__pycache__','*.so','*.dylib'))
    source_hashes = {name:bundle.sha(path/name) for name in
                     ('mp_cpu.py','mp_t4.py','mp_rays.json','seeds.json','quantities.json')}
    manifest = dict(files=source_hashes, bundles={k:v[0][-1] for k,v in inputs.items()},
                    grids={k:v[1] for k,v in inputs.items()},
                    compilation={p:core.compilation(p) for p in ('double','mixed')},
                    speed=[list(v) for v in SPEED],
                    physics={'therapy':cpu.sha(therapy.cuda_source()),'seed':cpu.sha(seed_core.cuda_source())})
    cpu.write(path/'registration.json',manifest)
    print(path)


def read_inputs():
    reg=json.loads((HERE/'registration.json').read_text())
    for name,digest in reg['files'].items():
        if bundle.sha(HERE/name)!=digest:
            raise ValueError('input SHA mismatch: '+name)
    if reg['speed']!=[list(v) for v in SPEED]:
        raise ValueError('speed history registration differs')
    for p,value in reg['compilation'].items():
        if core.compilation(p)!=value:
            raise ValueError('compilation differs: '+p)
    for name,src in [('therapy',therapy.cuda_source()),('seed',seed_core.cuda_source())]:
        if cpu.sha(src)!=reg['physics'][name]:
            raise ValueError('source differs: '+name)
    inputs={}
    for name in cpu.NAMES:
        loaded=bundle.load(HERE/'bundles'/name)
        if loaded[-1]!=reg['bundles'][name]:
            raise ValueError('bundle manifest differs: '+name)
        inputs[name]=loaded,reg['grids'][name]
    return reg,inputs


class CudaProbes:
    def __init__(self,cp,module):
        self.cp=cp
        self.module=module

    def __call__(self,name,n,args):
        cp=self.cp
        device=[]
        for arg in args:
            if isinstance(arg,np.ndarray):
                device.append(cp.asarray(arg))
            elif arg is None:
                device.append(np.uint64(0))
            elif isinstance(arg,ct.c_ulonglong):
                device.append(np.uint64(arg.value))
            else:
                device.append(np.int32(arg))
        self.module.get_function(name)(((n+127)//128,),(128,),tuple(device))
        cp.cuda.Stream.null.synchronize()
        for host,gpu in zip(args,device):
            if isinstance(host,np.ndarray):
                host[...] = cp.asnumpy(gpu)


def build_modules(cp):
    from chatcarlo.gpu.physics_sets import declaration, ELECTRON
    rules = declaration(specialization=ELECTRON)
    electron = ('-DP5_GPU','-DP5_RNG_PHILOX','--fmad=false','-DP8G_STACK_CAP=18',
                f'-DG5_SET_ID={rules["id"]}',f'-DG5_SET_TAG={rules["tag"]}ULL',
                '-DG5_TEST_LEGACY_ELECTRON=0')
    builds = {
        'double':(core.cuda_source(),tuple(core.compilation('double')['options']),
                  ('g1_histories_kernel','g2_histories_kernel','c3_table_probe_kernel','g5_relax_probe_kernel')),
        'mixed':(core.cuda_source('mixed'),cpu.options(),cpu.KERNELS),
        'therapy':(therapy.cuda_source(),electron+('-DT2_FIELD=1','-DT2_SOURCE_CHECK=0'),()),
        'seed':(seed_core.cuda_source(),electron+('-DT2_SEED=1','-DT2S_CHECK=0','-DT2_SEED_FAULT=0'),()),
    }
    modules={}
    for name,(source,options,kernels) in builds.items():
        module=cp.RawModule(code=source,backend='nvrtc',options=options)
        module.compile()
        for kernel in kernels:
            module.get_function(kernel).compile()
        modules[name]=module
    from cupy.cuda import nvrtc
    major,minor=cp.cuda.Device().compute_capability
    source,opts,_=builds['mixed']
    program=nvrtc.createProgram(source,'mp.cu',[],[])
    try:
        nvrtc.compileProgram(program,list(opts)+[f'--gpu-architecture=compute_{major}{minor}'])
        ptx=nvrtc.getPTX(program)
    finally:
        nvrtc.destroyProgram(program)
    if isinstance(ptx,bytes):
        ptx=ptx.decode()
    return modules,sum('.f64' in row for row in ptx.splitlines())


def score_boxes(reg):
    face=reg.get('score_face')
    if not face:
        return ()
    x,y=face['lo'];u,v=face['hi'];z=face['z']
    boxes=[('inside',[x,y,z-.05],[u,v,z]),('outside',[x,y,z],[u,v,z+.05])]
    if reg.get('crossings'):
        boxes.extend(boxes)
    return boxes


def checked_replace(text,before,after):
    if text.count(before)!=1:
        raise ValueError('validation source hook changed: '+before)
    return text.replace(before,after)


def statistical_source(original, precision, crossings, boxes):
    """Instrumentation for the registered face test only."""
    if precision=='mixed':
        return ('#define G5_MP_CROSSINGS\n' if crossings else '')+original
    if not boxes:
        return original
    # Permit air and solid contributions to the two dedicated validation boxes.
    filter_code='int nb=int(cfg[8]);if(m!=int(cfg[9]))return;'
    limit='if(nb==4)nb=2;' if crossings else ''
    source=checked_replace(original,filter_code,'int nb=int(cfg[8]);'+limit+'if(int(cfg[9])>=0 && m!=int(cfg[9]))return;')
    if not crossings:
        return source
    before='if(tally)g2_segment(tally,m,o,dir,hit[3]?hit[0]:ds,e,box_local);'
    # The legacy local loop uses the same line. Insert only in the current local loop.
    start=source.index('struct G5Photon {')
    tail=checked_replace(source[start:],before,before+'''
            if(tally && photon.fluorescent && dz!=0.){
                const double *lo=tally->cfg+2+tally->nm+10,*hi=lo+3;
                double cross=(hi[2]-z)/dz,xx=x+dx*cross,yy=y+dy*cross;
                if(cross>0. && cross<=(hit[3]?hit[0]:ds) &&
                   lo[0]<=xx && xx<hi[0] && lo[1]<=yy && yy<hi[1])
                    box_local[dz>0.?2:3]+=1.;
            }
''')
    return source[:start]+tail


def make_driver(name,loaded,grid,precision,registration=None):
    a=loaded[0]
    if registration is None and name=='g4':
        return core.Core(a,'cuda',precision=precision)
    boxes=score_boxes(registration) if registration else ()
    grid=g2_core.grid_from(grid) if grid else None
    if not registration or not boxes:
        return g2_core.Core(a,'cuda',grid=grid,precision=precision)
    original=core.cuda_source
    def source(p='double'):
        return statistical_source(original(p),p,registration.get('crossings',False),boxes)
    with patch.object(core,'cuda_source',source):
        return g2_core.Core(a,'cuda',grid=grid,boxes=boxes,precision=precision)


def measure(cp,driver,origin,dirs,energy,seed,fluor):
    entry='native' if isinstance(driver,g2_core.Core) else 'fn'
    f=getattr(driver,entry)
    start,end=cp.cuda.Event(),cp.cuda.Event()
    def invoke(*args):
        start.record()
        f(*args)
        end.record()
    setattr(driver,entry,invoke)
    before=time.perf_counter()
    try:
        driver.run(origin,dirs,energy,seed=seed,fluorescence=fluor)
        wall=time.perf_counter()-before
        end.synchronize()
    finally:
        setattr(driver,entry,f)
    return dict(kernel_ms=float(cp.cuda.get_elapsed_time(start,end)),wall_s=wall)


def timing(cp,inputs):
    rows={}
    cfg=json.loads((HERE/'seeds.json').read_text())
    for name,n in SPEED:
        loaded,grid=inputs[name]
        _,src,spec,settings,_=loaded
        keys=cfg[name]['production']['double'][0]
        args=(*sample_source_photons(src,n,np.random.default_rng(keys[1]),spec),
              keys[0],settings['fluorescence'])
        drivers={p:make_driver(name,loaded,grid,p) for p in ('double','mixed')}
        measurements={p:[] for p in drivers}
        for driver in drivers.values():
            measure(cp,driver,*args)
        for _ in range(3):
            for p,driver in drivers.items():
                measurements[p].append(measure(cp,driver,*args))
        ratio=np.median([r['kernel_ms'] for r in measurements['mixed']])/np.median(
            [r['kernel_ms'] for r in measurements['double']])
        rows[f'{name}/{n}']=dict(ratio=float(ratio),runs=measurements,status='pass' if ratio<=.45 else 'fail')
    return dict(status='pass' if all(r['status']=='pass' for r in rows.values()) else 'fail',configurations=rows)


def quantities(value, settings, reg, grid):
    names=settings['material_names']
    if set(names)!=set(reg['materials']):
        raise ValueError('material registration differs')
    output=dict(zip(('absorbed','escaped','detected'),value['endings']))
    output.update(interactions=value['scatter_sum'],fluorescence=value['n_fluorescence'])
    output.update({f'deposits/{m}':v for m,v in zip(names,value['deposits'])})
    edges=reg['escape_edges']
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        output[f'escape/{i}']=value['escaped_spectrum'][lo:hi].sum()
    if grid is not None:
        for name in ('kerma','h10'):
            z0=grid['origin_cm'][2]
            for k,v in enumerate(value[name].reshape(grid['shape']).sum(axis=(0,1))):
                output[f'{name}/z={int(z0+k)}']=v
    if reg.get('detector'):
        for c,image in enumerate(value['images'][:4]):
            output[f'image/{c}']=image.sum()
            for i,region in enumerate(np.array_split(image,4,axis=0)):
                for j,tile in enumerate(np.array_split(region,4,axis=1)):
                    output[f'image/{c}/{i}/{j}']=tile.sum()
    if reg.get('score_face'):
        score_names=('inside','outside','inside_to_outside','outside_to_inside')
        output.update({f'face/{k}':v for k,v in zip(score_names,value['box_sum'])})
    expected={row['name'] for row in reg['quantities']}
    if set(output)!=expected:
        raise ValueError('quantity registration differs')
    return {k: float(v) for k,v in output.items()}


def run_rows(drivers,loaded,grid,reg,seeds,n,deadline):
    _,src,spec,settings,_=loaded
    rows={}
    for precision,driver in drivers.items():
        rows[precision]=[]
        for seed,source_seed in seeds[precision]:
            rng=np.random.default_rng(source_seed)
            total={}
            for start in range(0,n,500_000):
                if time.monotonic()>=deadline:
                    raise TimeoutError('30 minute M4 budget')
                size=min(500_000,n-start)
                o,d,e=sample_source_photons(src,size,rng,spec)
                result=driver.run(o,d,e,seed=seed,start=start,fluorescence=settings['fluorescence'])
                for k,v in quantities(result,settings,reg,grid).items():
                    total[k]=total.get(k,0.)+v
            rows[precision].append({k:v/n for k,v in total.items()})
    return rows


def metrics(results, reg, rare=frozenset()):
    rows={}
    for spec in reg['quantities']:
        name=spec['name']
        x,y=(np.array([r[name] for r in results[p]]) for p in ('double','mixed'))
        means=[float(x.mean()),float(y.mean())]
        sem=float(np.hypot(x.std(ddof=1)/np.sqrt(len(x)),y.std(ddof=1)/np.sqrt(len(y))))
        r=sem/abs(means[0]) if means[0] else None
        z=(means[1]-means[0])/sem if sem else None
        if spec['structural_zero']:
            status='pass' if np.all(x==0) and np.all(y==0) else 'structural_zero_failure'
        elif name in rare and (0. in means or sem==0):
            status='unobserved'
        elif name in rare:
            status='z_failure' if abs(z)>4 else 'pass'
        elif 0. in means or r is None or r>EPS_SEM:
            status='insufficient'
        elif sem==0:
            status='zero_sem'
        else:
            status='z_failure' if abs(z)>4 else 'pass'
        rows[name]=dict(means=means,combined_sem=sem,relative_sem=r,z=z,status=status)
    return rows


def statistics(inputs,started):
    registration=json.loads((HERE/'quantities.json').read_text())
    seeds=json.loads((HERE/'seeds.json').read_text())
    deadline=started+STATISTICS_LIMIT
    if set(registration)!=set(seeds) or set(seeds)!=set(inputs):
        raise ValueError('scene registration differs')
    report={}
    drivers={}
    try:
        for name,(loaded,grid) in inputs.items():
            reg=registration[name]
            drivers[name]={p:make_driver(name,loaded,grid,p,reg) for p in ('double','mixed')}
            d=drivers[name]
            a,src,spec,settings,_=loaded
            o,v,e=sample_source_photons(src,10_000,np.random.default_rng(20261206),spec)
            for p,driver in d.items():
                records=driver.run(o,v,e,seed=20261206,fluorescence=settings['fluorescence'],record=True)
                core.check_energy(records,e.astype(np.float32) if p=='mixed' else e)
                for bad in (dict(records,deposits=records['deposits']*.99),
                            dict(records,terminals=records['terminals'][records['terminals'][:,1]<-1])):
                    try:
                        core.check_energy(bad,e.astype(np.float32) if p=='mixed' else e)
                    except ValueError:
                        continue
                    raise ValueError('energy omission not detected: '+name+'/'+p)
            n=reg['pilot_histories']
            pilot=run_rows(d,loaded,grid,reg,seeds[name]['pilot'],n,deadline)
            first=metrics(pilot,reg)
            report[name]=dict(pilot=first,pilot_histories=n,
                              compilation={p:driver.compilation for p,driver in d.items()})
            if any(0. in row['means'] and row['status']=='insufficient' for row in first.values()):
                n*=4
                pilot=run_rows(d,loaded,grid,reg,seeds[name]['pilot4'],n,deadline)
                first=metrics(pilot,reg)
                report[name].update(pilot4=first,pilot4_histories=n)
            rare=sorted(k for k,row in first.items() if row['status']=='insufficient'
                        and (0. in row['means'] or row['relative_sem'] is None or row['relative_sem']>RARE_SEM))
            report[name]['rare']=rare
            if any(row['status']=='structural_zero_failure' for row in first.values()):
                return dict(status='fail',scenes=report)
            scale=max([1.]+[(v['relative_sem']/EPS_SEM)**2*2/10*SIZE_MARGIN for k,v in first.items()
                            if v['relative_sem'] is not None and k not in rare])
            report[name]['batch_histories']=int(np.ceil(n*scale))
        for phase in ('production','retry'):
            exceed=0
            for name,(loaded,grid) in inputs.items():
                reg=registration[name]
                n=report[name]['batch_histories']
                rows=run_rows(drivers[name],loaded,grid,reg,seeds[name][phase],n,deadline)
                outcome=metrics(rows,reg,frozenset(report[name]['rare']))
                report[name][phase]=dict(metrics=outcome,batches=rows)
                status=[v['status'] for v in outcome.values()]
                # User decision 2026-12-06 (run 3): in production, a non-rare quantity above 0.5% is
                # recorded but judged by z alone; an unobserved non-rare quantity is still insufficient.
                for k,v in outcome.items():
                    if v['status']=='insufficient' and v['combined_sem']>0 and 0. not in v['means']:
                        v['status']='z_failure' if abs(v['z'])>4 else 'pass'
                        v['above_eps_sem']=True
                status=[v['status'] for v in outcome.values()]
                if 'insufficient' in status:
                    return dict(status='insufficient',scenes=report)
                if any(s not in ('pass','z_failure','unobserved') for s in status):
                    return dict(status='fail',scenes=report)
                exceed+=status.count('z_failure')
            if not exceed:
                return dict(status='pass',scenes=report)
            if exceed>1 or phase=='retry':
                return dict(status='fail',scenes=report)
    except TimeoutError as exc:
        return dict(status='insufficient',reason=str(exc),scenes=report)


def all_gates():
    import cupy as cp
    started=time.monotonic()
    device_name=cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(device_name,bytes):
        device_name=device_name.decode()
    if 'T4' not in device_name:
        raise ValueError('registered device is T4')
    reg,inputs=read_inputs()
    try:
        modules,ptx=build_modules(cp)
    except Exception as exc:
        cpu.write(HERE/'mp_t4.json',dict(registration=reg,status='fail',m1=dict(status='fail',error=str(exc))))
        return
    probe=CudaProbes(cp,modules['mixed'])
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp)
        ref=cpu.probe_reference(work)
        m2=cpu.m2(inputs,ref,probe)
        m3=cpu.m3(inputs,probe,ref)
        baseline=cpu.m3(inputs,cpu.CpuProbes(work),ref)
        for name,row in m3['rays'].items():
            if row['classification']=='match' and any(row[k]!=baseline['rays'][name][k] for k in
                                                      ('ending','history_materials','pixel','cells')):
                m3['status']='fail'
                if name not in m3['failed']:
                    m3['failed'].append(name)
    report=dict(registration=reg,m1=dict(status='pass',ptx_f64_lines=ptx),m2=m2,m3=m3)
    if m2['status']==m3['status']=='pass':
        report['m4']=statistics(inputs,started)
        if report['m4']['status']=='pass':
            report['m5']=timing(cp,inputs)
    report['status']='pass' if all(report.get(k,{}).get('status')=='pass' for k in ('m1','m2','m3','m4','m5')) else 'fail'
    cpu.write(HERE/'mp_t4.json',report)
    print(report['status'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','all'))
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':
        if args.out is None:
            parser.error('prepare requires --out')
        prepare(args.out.resolve())
    else:
        all_gates()


if __name__=='__main__':
    main()
