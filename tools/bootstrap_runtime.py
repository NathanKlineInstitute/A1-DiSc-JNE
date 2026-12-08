"""Restore authenticated historical NetPyNE source into a private build tree."""
import hashlib, importlib.util, json, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bootstrap():
    spec=json.loads((ROOT/'environment/netpyne_source_manifest.json').read_text())
    installed=Path(importlib.util.find_spec('netpyne').origin).parent.parent
    dest=ROOT/'build/runtime'
    for name,identity in spec['files'].items():
        source=ROOT/'legacy/dependency_overlays'/name if name in spec['overlays'] else installed/name
        assert source.is_file(),str(source)
        expected=identity['historical'] if name in spec['overlays'] else identity['upstream']
        assert digest(source)==expected,'Dependency source differs: '+str(source)
        target=dest/name
        if target.exists():
            assert digest(target)==identity['historical'],'Existing runtime differs: '+name
        else:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        assert digest(target)==identity['historical']
    result={'pass':True,'python_files':len(spec['files']),'overlays':spec['overlays'],'runtime':'build/runtime','installed_environment_modified':False}
    (ROOT/'build/dependency_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':print(json.dumps(bootstrap(),indent=2))
