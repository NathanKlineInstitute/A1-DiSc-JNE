"""Run the frozen historical model or an explicitly reduced engineering smoke."""
import argparse,hashlib,json,os,runpy,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['smoke','manuscript'],required=True)
    p.add_argument('--trial',default='peak_trial_1')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cpus',help='Explicit Linux CPU IDs/ranges, one physical CPU per MPI rank')
    args=p.parse_args()
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    os.environ['MPLBACKEND']='Agg'
    from mpi4py import MPI
    rank=MPI.COMM_WORLD.rank
    if args.cpus:
        cores=[]
        for item in args.cpus.split(','):
            if '-' in item:
                lo,hi=map(int,item.split('-'));cores.extend(range(lo,hi+1))
            else:cores.append(int(item))
        assert len(set(cores))==len(cores) and len(cores)>=MPI.COMM_WORLD.size
        os.sched_setaffinity(0,{cores[rank]})
    manifest=json.loads((ROOT/'configs/manifest.json').read_text())
    entry=next(x for x in manifest if x['label']==args.trial)
    original=ROOT/'configs'/(args.trial+'.json')
    assert hashlib.sha256(original.read_bytes()).hexdigest()==entry['config_sha256']
    hashes=json.loads((ROOT/'verification/MODEL_RELEASE_HASHES.json').read_text())
    for n,d in hashes.items():assert hashlib.sha256((ROOT/'model'/n).read_bytes()).hexdigest()==d,n
    assert (ROOT/'build/dependency_validation.json').exists(),'Run tools/bootstrap_runtime.py first'
    deps=json.loads((ROOT/'environment/netpyne_source_manifest.json').read_text())
    for n,d in deps['files'].items():assert hashlib.sha256((ROOT/'build/runtime'/n).read_bytes()).hexdigest()==d['historical'],n
    result=args.output.resolve()
    if rank==0:
        result.mkdir(parents=True,exist_ok=False)
        c=json.loads(original.read_text())
        overrides=[]
        if args.mode=='smoke':
            overrides=[{'path':'sim.duration','original':c['sim']['duration'],'value':5.0},{'path':'netParams.popParams[*].numCells','value':1}]
            c['sim']['duration']=5.0
        (result/'run_config.json').write_text(json.dumps(c,indent=2)+'\n')
        (result/'launch.json').write_text(json.dumps({'mode':args.mode,'trial':args.trial,'historical_config_sha256':entry['config_sha256'],'overrides':overrides,'mpi_ranks':MPI.COMM_WORLD.size,'started_unix':time.time(),'argv':sys.argv,'affinity_rank0':sorted(os.sched_getaffinity(0))},indent=2)+'\n')
    MPI.COMM_WORLD.Barrier()
    os.environ['A1_RELEASE_OUTPUT_ROOT']=str(result)
    os.environ['A1_RELEASE_MODE']=args.mode
    os.environ['A1_RELEASE_TRIAL']=args.trial
    os.environ['A1_RELEASE_ROOT']=str(ROOT)
    sys.path[:0]=[str(ROOT/'build/runtime'),str(ROOT/'tools'),str(ROOT/'model')]
    import neuron
    neuron.h.nrnmpi_init()
    assert neuron.__version__=='8.2.6',neuron.__version__
    assert neuron.load_mechanisms(str(ROOT/'build/mechanisms')),'Compiled mechanisms unavailable'
    sys.argv=[str(ROOT/'model/sim.py'),str(result/'run_config.json'),'-nogui']
    os.chdir(str(ROOT/'model'))
    runpy.run_path(str(ROOT/'model/sim.py'),run_name='__main__')
if __name__=='__main__':main()
