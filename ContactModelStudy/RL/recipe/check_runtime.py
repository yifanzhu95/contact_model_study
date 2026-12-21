"""Load the training modules and compile model descriptions on CPU, without stepping."""
import importlib, sys
from workspace import P, OUT, ROOT
from runtime_unified_v2 import load_runtime
load_runtime(P/"runtime_lock_v1.json")
for name in [sys.argv[1],"evaluate_recipe","m3_adapter","comfree_warp","comfree_warp_v1","newton","mujoco_warp"]:
    module = importlib.import_module(name)
    print(name, module.__file__)
import mujoco, numpy as np
for path in [OUT/"models/scene_rollout.xml",OUT/"models/scene_eval.xml",OUT/"mesh_assets/complete_nominal.xml"]:
    model = mujoco.MjModel.from_xml_path(str(path))
    assert model.nu==model.na==16 and abs(float(model.body("obj").mass[0])-.070)<1e-6
    print(path.name,model.nq,model.nv,model.nu)
for name,n in [("train",4096),("validation",32)]:
    with np.load(OUT/"initialization_xy"/(name+".npz")) as z:
        assert z["ready"].all() and len(z["ready"])>=n and z["activation"].shape[1]==16
        print(name,len(z["ready"]))
from hold_env import feedback
import torch
b=torch.zeros((1,23)); b[0,19]=1
g=torch.zeros((1,7)); g[0,3]=1
r=feedback(b,b,torch.zeros((1,22)),g,torch.tensor([False]),torch.tensor([True]))
assert abs(r["reward"].item()-.064*5.02)<1e-6
print("Runtime import, model, bank and reward checks passed.")
