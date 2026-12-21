"""Record numerical runtime and hardware without changing numerical flags."""
from workspace import P, OUT, sha
import hashlib, json, platform, socket, subprocess


def describe():
    import torch, numpy, warp, mujoco
    process=subprocess.run(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
    return dict(host=socket.gethostname(),GPU_name=torch.cuda.get_device_name(),GPU_capability=list(torch.cuda.get_device_capability()),GPU_inventory=process.stdout.strip().splitlines(),driver_query_exit=process.returncode,torch=torch.__version__,CUDA_runtime=torch.version.cuda,numpy=numpy.__version__,warp=warp.__version__,mujoco=mujoco.__version__,python=platform.python_version(),float32_matmul_precision=torch.get_float32_matmul_precision(),cuda_matmul_TF32=torch.backends.cuda.matmul.allow_tf32,cudnn_TF32=torch.backends.cudnn.allow_tf32,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,runtime_lock_sha256=sha(P/'runtime_lock_v1.json'),record_only_no_flags_modified=True)


def learning_fingerprint(runner):
    """Compare cold-start tensors, not just matching integer seeds."""
    import torch
    digest=hashlib.sha256()
    for role,module in [('actor',runner.alg.actor),('critic',runner.alg.critic)]:
        for key,value in sorted(module.state_dict().items()):
            if not torch.is_tensor(value):
                digest.update(str((role,key)).encode());digest.update(json.dumps(value,sort_keys=True,default=str).encode());continue
            tensor=value.detach().cpu().contiguous()
            digest.update(str((role,key,str(tensor.dtype),tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
