"""Explicit runtime verification, portable to the isolated lab3 mirror."""
from workspace import *
from importlib import metadata
def load_runtime(lock_path):
    assert Path(sys.executable).absolute()==PYTHON.absolute(),(sys.executable,str(PYTHON))
    for n,v in {'mujoco':'3.14.0','mujoco-warp':'3.14.0','warp-lang':'1.17.0','newton':'1.6.0','comfree_warp':'0.3.0','rsl-rl-lib':'5.5.1'}.items():
        d=metadata.distribution(n);assert d.version==v,(n,d.version)
        if n == 'comfree_warp':assert Path(d.locate_file('')).resolve()==PIN.resolve()
    import ContactModelStudy
    assert Path(ContactModelStudy.__file__).resolve().is_relative_to((ROOT/'ContactModelStudy').resolve())
    scene=P/'native_scene_signature.xml'
    assert sha(scene)=='49f2c66e4f19fec8aa1296e72e1be356a44264fe5dda04dc322b37138eec3255'
    return json.loads(Path(lock_path).read_text())
