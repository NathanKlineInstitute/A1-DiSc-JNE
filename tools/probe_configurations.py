"""Resolve all retained configurations without instantiating cells or advancing time."""
import json,os,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'build/runtime'),str(ROOT/'model')]
import netpyne,neuron
os.chdir(str(ROOT/'model'))
source=(ROOT/'model/sim.py').read_text().split('onServer = False')[0]
entries=json.loads((ROOT/'configs/manifest.json').read_text())
runtime={'saveFolder','filename','simLabel','recordCells','analysis','tstop','use_fast_imem'}
rows=[]
os.environ['A1_RELEASE_OUTPUT_ROOT']='unused_config_probe'
for item in entries:
    trial=item['label'];sys.argv=['probe',str(ROOT/'configs'/(trial+'.json'))]
    conf=types.ModuleType('conf');exec(compile((ROOT/'model/conf.py').read_text(),'conf.py','exec'),conf.__dict__);sys.modules['conf']=conf
    ns={};exec(compile(source,'historical_model_definition','exec'),ns)
    c=json.loads(json.dumps(ns['cfg'].__dict__))
    expected=json.loads((ROOT/'reference/saved_configs'/(trial+'.json')).read_text())
    differences={k:{'expected':v,'actual':c.get(k,'MISSING')} for k,v in expected.items() if k not in runtime and c.get(k,'MISSING')!=v}
    rows.append({'trial':trial,'pass':not differences,'differences':differences,'scientific_keys_compared':len(set(expected)-runtime)})
out={'pass':all(x['pass'] for x in rows),'category':'A_resolved_configuration_only','cells_created':False,'simulation_advanced':False,'trials':rows}
(ROOT/'verification/RESOLVED_CONFIGURATIONS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'pass':out['pass'],'resolved':len(rows),'failures':[x for x in rows if not x['pass']]},indent=2))
raise SystemExit(0 if out['pass'] else 1)
