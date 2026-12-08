"""Run provenance and MPI-safe output serialization; no physiology changes."""
import copy,hashlib,json,os,pickle,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(os.environ['A1_RELEASE_ROOT'])
OUT=Path(os.environ['A1_RELEASE_OUTPUT_ROOT'])
START=time.time()
def js(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True,default=str)+'\n')
def plain(value):
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(x) for x in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value
def before_initialize(cfg,netParams):
    from neuron import h
    from mpi4py import MPI
    trial=os.environ['A1_RELEASE_TRIAL'];mode=os.environ['A1_RELEASE_MODE']
    expected=json.loads((ROOT/'reference/saved_configs'/(trial+'.json')).read_text())
    # Output bookkeeping and population record lists are completed by NetPyNE
    # during instantiation; compare scientific configuration before execution.
    runtime={'saveFolder','filename','simLabel','recordCells','analysis','tstop','use_fast_imem'}
    if mode=='smoke':runtime|={'duration','printPopAvgRates'}
    actual=plain(cfg.__dict__)
    mismatches={k:{'reference':v,'actual':actual.get(k,'MISSING')} for k,v in expected.items() if k not in runtime and k in actual and plain(v)!=actual[k]}
    missing=set(expected)-set(actual)
    result={'pass':not mismatches and not missing,'mismatches':mismatches,'compared_keys':sorted(set(expected)&set(actual)-runtime),'runtime_exclusions':sorted(runtime),'missing_reference_keys':sorted(missing),'fast_imem_note':'setupRecordLFP enables this flag after instantiation; checked against saved configuration after execution'}
    if MPI.COMM_WORLD.rank==0:js(OUT/'configuration_comparison.json',result)
    assert not mismatches and not missing,'Historical configuration discrepancy; inspect configuration_comparison.json'
    if mode=='smoke':
        for pop in netParams.popParams.values():pop['numCells']=1
    if MPI.COMM_WORLD.rank==0:
        js(OUT/'resolved_simConfig.json',actual)
        js(OUT/'population_specification.json',plain(netParams.popParams))
        js(OUT/'resolved_netParams.json',plain(netParams.__dict__))
    js(OUT/('rank_%03d_environment.json'%MPI.COMM_WORLD.rank),{'affinity':sorted(os.sched_getaffinity(0)),'rank':MPI.COMM_WORLD.rank,'python':sys.version,'neuron':h.nrnversion(),'netpyne_path':__import__('netpyne').__file__})
def after_simulation(sim,cfg,dconf):
    expected=json.loads((ROOT/'reference/saved_configs'/(os.environ['A1_RELEASE_TRIAL']+'.json')).read_text())
    assert cfg.use_fast_imem==expected['use_fast_imem']==True
    if sim.rank==0:js(OUT/'resolved_simConfig.json',plain(cfg.__dict__))
    # Preserve geometry before NetPyNE serialization removes live objects.
    local={}
    for cell in sim.net.cells:
        cell.calcAbsSegCoords()
        tags=copy.deepcopy(cell.tags)
        tags['segCoords']={k:np.asarray(v).copy() for k,v in cell._segCoords.items()}
        local[cell.gid]=tags
    with (OUT/('geometry_rank_%03d.pkl'%sim.rank)).open('wb') as f:pickle.dump(local,f,protocol=4)
    sim.pc.barrier()
    sim.saveDataInNodes(saveFolder=str(OUT))
    sim.gatherDataFromFiles(saveFolder=str(OUT),saveMerged=False)
    # Historical NetPyNE 1.0.7 gatherDataFromFiles waits at an extra barrier
    # on non-root ranks only. Match it here without modifying that source.
    if sim.rank==0:sim.pc.barrier()
    if sim.rank==0:
        trial=OUT/cfg.simLabel;trial.mkdir(exist_ok=False)
        cells={}
        for rank in range(int(sim.nhosts)):
            with (OUT/('geometry_rank_%03d.pkl'%rank)).open('rb') as f:part=pickle.load(f)
            assert not set(cells)&set(part);cells.update(part)
        cells=dict(sorted(cells.items()))
        for name,data in [('simConfig.pkl',cfg),('simData.pkl',sim.allSimData),('cellsData.pkl',cells),('popsData.pkl',sim.net.allPops)]:
            with (trial/name).open('wb') as f:pickle.dump(data,f,protocol=4)
        js(OUT/'execution_result.json',{'status':'SIMULATION_EXECUTED_OUTPUT_VALIDATION_PENDING','simulation_ms':float(sim.h.t),'duration_ms':cfg.duration,'seconds':time.time()-START,'n_cells':len(cells),'n_populations':len(sim.net.pops),'mode':os.environ['A1_RELEASE_MODE'],'output_trial':cfg.simLabel})
        print('A1_RELEASE_SIMULATION_COMPLETE',flush=True)
    sim.pc.barrier()
    sim.pc.done()
