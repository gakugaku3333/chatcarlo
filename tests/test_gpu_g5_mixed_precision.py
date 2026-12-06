"""CPU verification of diagnostic mixed precision and its CUDA approval ABI."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from chatcarlo.gpu import approval, bundle, colab_driver, contracts, core, engine, g2_core
from chatcarlo.gpu.engine import run as run_gpu
from chatcarlo.gpu.source_host import sample_source_photons

G5 = Path(__file__).resolve().parents[1]/'docs/validation/gpu/g5'
sys.path.insert(0,str(G5))

import mp_cpu
from c3_gate import scenarios


class DeviceArray(np.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


class NativeFunction:
    def __init__(self, module, name):
        self.module, self.name = module,name

    def compile(self):
        pass

    def __call__(self, grid, block, args):
        if self.name == 'g5_physics_set_kernel':
            declaration=core.physics_sets.declaration()
            args[0][:]=declaration['id'],declaration['tag']
            return
        native=[]
        for x in args:
            if isinstance(x,np.ndarray):
                native.append(x)
            elif isinstance(x,np.uint64):
                native.append(mp_cpu.ct.c_ulonglong(int(x)) if int(x) else None)
            else:
                native.append(int(x))
        self.module.probe(self.name,int(args[14]),native)


def fake_cupy(probe, fault=None):
    class Module:
        def __init__(self, *, code, options, backend):
            self.code,self.options=code,options
            if fault == 'options':
                self.options=options+('--use_fast_math',)
            self.probe=probe

        def get_function(self,name):
            return NativeFunction(self,name)

    def zeros_like(value):
        dtype=np.float32 if fault=='output_dtype' and value.dtype==np.float64 else value.dtype
        return np.zeros(value.shape,dtype=dtype).view(DeviceArray)
    return SimpleNamespace(RawModule=Module, ndarray=DeviceArray, uint64=np.uint64,
                           asarray=lambda x:np.asarray(x).copy().view(DeviceArray),
                           asnumpy=np.asarray, zeros=lambda *a,**kw:np.zeros(*a,**kw).view(DeviceArray),
                           zeros_like=zeros_like,
                           cuda=SimpleNamespace(Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda:None))))


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    work=tmp_path_factory.mktemp('mixed-native')
    return work,mp_cpu.CpuProbes(work),mp_cpu.probe_reference(work)


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    return mp_cpu.build_inputs(tmp_path_factory.mktemp('mixed-bundles'))


def test_m1_assembly_and_fail_closed(native,monkeypatch):
    work,_,_=native
    mp_cpu.assembly(work)
    real=Path.read_text
    def changed(self,*args,**kwargs):
        text=real(self,*args,**kwargs)
        return text.replace('const double *x,double *out','const double *z,double *out') if self.name=='photon_table.h' else text
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(ValueError,match='replacements'):
        core.cuda_source('mixed')
    with pytest.raises(ValueError,match='requires CUDA'):
        core.Core({},precision='mixed')


def test_m2_physical_values(inputs,native):
    _,probe,reference=native
    report=mp_cpu.m2(inputs,reference,probe)
    assert report['status']=='pass',report['failed']


def test_m3_rays_and_m7_moments(inputs,native):
    _,probe,reference=native
    result=mp_cpu.m3(inputs,probe,reference)
    assert result['status']=='pass',{k:result['rays'][k]['mismatch'] for k in result['failed']}
    assert mp_cpu.m7(probe)['status']=='pass'
    assert mp_cpu.health_faults()['status']=='pass'


@pytest.mark.parametrize('name',mp_cpu.NAMES)
def test_m6_registered_inputs(name,inputs,native,monkeypatch,tmp_path):
    _,probe,_=native
    loaded,grid=inputs[name]
    a,src,sp,settings,_=loaded
    scene=scenarios()[name][1]
    monkeypatch.setitem(sys.modules,'cupy',fake_cupy(probe))
    real=core.mixed_precision_check
    seen=[]
    def observe(*args):
        value=real(*args)
        seen.append(value)
        return value
    monkeypatch.setattr(core,'mixed_precision_check',observe)
    opts=dict(engine='gpu',gpu_device='colab',gpu_precision='mixed',seed=42,n_histories=2,
              dose_grid=grid is not None,resolution=1.)
    prepared=approval.prepare(scene,opts,tmp_path/'run')
    preview=seen.pop()
    job=json.loads((prepared/'job.json').read_text())
    assert colab_driver.validate_job(job,a,src)=='mixed'
    validate=seen.pop()
    g=g2_core.grid_from(grid) if grid else None
    cls=g2_core.Core if g else core.Core
    driver=cls(a,'cuda',precision='mixed',**({'grid':g} if g else {}))
    o,d,e=sample_source_photons(src,2,np.random.default_rng(7),sp)
    driver.run(o,d,e,seed=42,record=True)
    run=seen.pop()
    run_gpu(scene,2,42,2,g is not None,1,False,scenarios()[name][2],None,'cuda',7,1.,'mixed')
    for geometry in (validate,run,*seen):
        for k in preview:
            np.testing.assert_array_equal(geometry[k],preview[k])


def test_mixed_energy_limit_uses_unrounded_source(inputs,native,monkeypatch):
    _,probe,_=native
    a=inputs['g2b'][0][0]
    monkeypatch.setitem(sys.modules,'cupy',fake_cupy(probe))
    driver=core.Core(a,'cuda',precision='mixed')
    o=np.array([[0.,0.,-1.]])
    d=np.array([[0.,0.,1.]])
    driver.run(o,d,np.array([150.]),seed=7,record=True)
    above=np.nextafter(150.,np.inf)
    assert np.float32(above)==150.
    with pytest.raises(ValueError,match='exceeds 150'):
        driver.run(o,d,np.array([above]),seed=7)


@pytest.mark.parametrize('failure',('width','gap','collapsed','direction','distant','zero_width'))
def test_m6_rejects_at_every_entry(failure,inputs,native,monkeypatch,tmp_path):
    _,probe,_=native
    loaded,_=inputs['g2b']
    a,src,sp,settings,manifest=loaded
    a=dict(a)
    src=dict(src)
    a['world']=np.array([0.,0.,0.,65.,65.,65.])
    if failure=='direction':
        src['direction']=[0.,0.,1.01]
    elif failure=='zero_width':
        a['centers']=np.array([[30.,30.,30.]]);a['halves']=np.array([[15.,15.,1e-8]])
    elif failure=='width':
        a['halves']=np.array([[15.,15.,2e-5]])
    elif failure=='distant':
        a['halves']=np.array([[4e-5,15.,15.]])
        src.update(position=[-2048.,0.,0.],direction=[1.,0.,0.])
    else:
        gap=2e-5 if failure=='gap' else 2e-9
        a['centers']=np.array([[30.,0.,0.],[50.+gap,0.,0.]])
        a['halves']=np.array([[10.,10.,10.],[10.,10.,10.]])
        a['materials']=np.array([1,1],np.int64)
    job=dict(mode='batches',device='cuda',precision='mixed',compilation=core.compilation('mixed'))
    source=np.array([src['position']],float),np.array([src['direction']],float),np.array([60.])
    monkeypatch.setitem(sys.modules,'cupy',fake_cupy(probe))
    match={'direction':'unit source','gap':'face separation','collapsed':'collapse','width':'width','distant':'width','zero_width':'collapses to 0'}[failure]
    if failure!='direction':
        # User decision 2026-12-07: spacing problems warn and run; only invalid directions reject.
        with pytest.warns(RuntimeWarning,match=match):
            colab_driver.validate_job(job,a,src)
        return
    with pytest.raises(ValueError,match=match):
        colab_driver.validate_job(job,a,src)
    driver=core.Core(a,'cuda',precision='mixed')
    with pytest.raises(ValueError,match=match):
        driver.run(*source,seed=44)
    monkeypatch.setattr(bundle,'create',lambda *x,**kw:manifest)
    monkeypatch.setattr(bundle,'load',lambda *x:(a,src,sp,settings,manifest))
    scene=scenarios()['g2b'][1]
    with pytest.raises(ValueError,match=match):
        engine.run(scene,2,42,2,False,1,True,None,None,'cuda',7,precision='mixed')
    opts=dict(engine='gpu',gpu_device='colab',gpu_precision='mixed',seed=44)
    with pytest.raises(ValueError,match=match):
        approval.prepare(scene,opts,tmp_path/'rejected')


@pytest.fixture
def approved(native,monkeypatch,tmp_path):
    _,probe,_=native
    monkeypatch.setitem(sys.modules,'cupy',fake_cupy(probe))
    # Replay in a separate function with NumPy, emulating the VM subprocess.
    def subprocess_call(args,**kwargs):
        colab_driver.source_reference(args[args.index('--bundle')+1],
                                       args[args.index('--job')+1],args[args.index('--out')+1])
    scene=scenarios()['g2b'][1]
    opts=dict(engine='gpu',gpu_device='colab',gpu_precision='mixed',seed=44,n_histories=4,batch_size=2,
              dose_grid=True,resolution=5.)
    path=approval.prepare(scene,opts,tmp_path/'approved')
    approval.approve(path)
    cond=json.loads((path/'generation.json').read_text())['condition']
    approval.require(path,cond)
    monkeypatch.setattr(colab_driver.subprocess,'run',subprocess_call)
    return path,cond,probe


def test_approval_mixed_replay_resume_and_receipt(approved):
    path,cond,_=approved
    base,jobpath,out=path/'bundle',path/'job.json',path/'results'
    job=cond['job']
    colab_driver.worker(base,jobpath,out)
    names={f'batch_{b:06d}.npz' for b in range(2)}
    approval.verify_batches(base,job,out)
    timestamps={name:(out/name).stat().st_mtime_ns for name in names}
    colab_driver.worker(base,jobpath,out)
    _,timing=approval.verify_batches(base,job,out,names)
    assert timing['reused_batches']==2
    assert {name:(out/name).stat().st_mtime_ns for name in names}==timestamps
    p=out/'batch_000000.npz.receipt.json'
    receipt=json.loads(p.read_text())
    receipt['compilation']['source_sha256']='0'*64
    p.write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='receipt compilation mismatch'):
        approval.verify_batches(base,job,out)
    with pytest.raises(ValueError,match='reused batch compilation'):
        colab_driver.worker(base,jobpath,out)


def test_approval_mixed_cannot_reuse_double_or_old(approved):
    path,cond,_=approved
    j=path/'job.json'
    different=dict(cond,job=dict(cond['job'],precision='double',compilation=core.compilation('double')))
    with pytest.raises(ValueError,match='condition mismatch'):
        approval.require(path,different)
    legacy={k:v for k,v in cond['job'].items() if k not in ('precision','compilation')}
    j.write_text(json.dumps(legacy))
    before=json.loads((path/'generation.json').read_text())
    contracts.seal(path,dict(cond,job=legacy),before['files'])
    approval.approve(path)
    with pytest.raises(ValueError,match='reapprove'):
        approval.require(path,cond)
    with pytest.raises(ValueError,match='reapprove'):
        colab_driver.worker(path/'bundle',j,path/'results')


@pytest.mark.parametrize('fault',('options','output_dtype','g2_swap'))
def test_approval_real_arguments_are_checked(approved,fault,monkeypatch):
    path,cond,probe=approved
    monkeypatch.setitem(sys.modules,'cupy',fake_cupy(probe,fault))
    if fault=='g2_swap':
        monkeypatch.setenv('CHATCARLO_G4_FAULT', 'g2_swap')
        (path/'fault.json').write_text(json.dumps(dict(fault=fault)))
    with pytest.raises(ValueError,match='compilation mismatch|output ABI mismatch|output mapping mismatch'):
        colab_driver.worker(path/'bundle',path/'job.json',path/'results')
    assert not list((path/'results').glob('batch_*.npz'))
