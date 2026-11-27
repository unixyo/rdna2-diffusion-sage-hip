#!/usr/bin/env python3
"""CPU-only isolated build for fused attention I/O candidates."""
from __future__ import annotations
import hashlib,json,os,re,subprocess,sys,sysconfig,time
from pathlib import Path
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["HIP_VISIBLE_DEVICES"]="-1"
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    os.nice(10)
    cores=os.sched_getaffinity(0).intersection({12,13,14,15})
    if cores: os.sched_setaffinity(0,cores)
    manifest={"torch":str(torch.__version__),"hip":torch.version.hip,
        "production_attention_sha256":sha(ROOT/"src/librdna2_attention_v3.so"),
        "source_sha256":{p.name:sha(p) for p in (HERE/"attention_io.h",HERE/"attention_io.hip",HERE/"attention_io_cpp.cpp")},
        "gpu_execution":False}
    cmd=["hipcc","-O3","--offload-arch=gfx1030","-shared","-fPIC",
         "-Rpass-analysis=kernel-resource-usage",str(HERE/"attention_io.hip"),"-o",str(HERE/"libattention_io.so")]
    start=time.perf_counter()
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    (HERE/"hip.stdout.log").write_bytes(proc.stdout)
    (HERE/"hip.stderr.log").write_bytes(proc.stderr)
    text=(proc.stdout+proc.stderr).decode(errors="replace")
    hip={"command":cmd,"returncode":proc.returncode,"wall_s":time.perf_counter()-start,
        "kernels":text.count("Function Name:"),
        "vgpr_spills":len(re.findall(r"VGPRs Spill: [1-9]",text)),
        "sgpr_spills":len(re.findall(r"SGPRs Spill: [1-9]",text)),
        "scratch":len(re.findall(re.escape("ScratchSize [bytes/lane]: ")+"[1-9]",text)),
        "warnings":len(re.findall("warning:",text,flags=re.I))}
    hip["pass"]=not any(hip[k] for k in ("returncode","vgpr_spills","sgpr_spills","scratch","warnings")) and hip["kernels"]>0
    manifest["hip_build"]=hip
    (HERE/"build_results.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(hip),flush=True)
    if not hip["pass"]:
        sys.stderr.write(proc.stderr.decode(errors="replace"))
        raise SystemExit("HIP build gate failed")
    torch_root=Path(torch.__file__).resolve().parent
    extension=HERE/("attention_io_cpp"+sysconfig.get_config_var("EXT_SUFFIX"))
    cmd=[os.environ.get("CXX","g++"),"-O3","-shared","-fPIC","-std=c++17",
         "-D__HIP_PLATFORM_AMD__","-DUSE_ROCM",
         f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
         "-DTORCH_EXTENSION_NAME=attention_io_cpp","-Wall","-Wextra","-Werror","-Wno-unused-parameter"]
    for path in (sysconfig.get_path("include"),torch_root/"include",torch_root/"include/torch/csrc/api/include"):
        cmd.extend(["-isystem",str(path)])
    if Path("/opt/rocm/include").is_dir(): cmd.extend(["-isystem","/opt/rocm/include"])
    cmd.extend([str(HERE/"attention_io_cpp.cpp"),"-L"+str(HERE),"-lattention_io",
        "-L"+str(ROOT/"src"),"-lrdna2_attention_v3","-L"+str(torch_root/"lib"),
        "-ltorch","-ltorch_python","-lc10","-lc10_hip",
        "-Wl,-rpath,$ORIGIN","-Wl,-rpath,$ORIGIN/../../src",
        "-Wl,-rpath,"+str(torch_root/"lib"),"-o",str(extension)])
    start=time.perf_counter()
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    (HERE/"cpp.stdout.log").write_bytes(proc.stdout)
    (HERE/"cpp.stderr.log").write_bytes(proc.stderr)
    cpp={"command":cmd,"returncode":proc.returncode,"stderr_bytes":len(proc.stderr),"wall_s":time.perf_counter()-start}
    cpp["pass"]=proc.returncode==0 and not proc.stderr
    manifest["cpp_build"]=cpp
    manifest["pass"]=hip["pass"] and cpp["pass"]
    if cpp["pass"]:
        manifest["extension"]=extension.name
        manifest["extension_sha256"]=sha(extension)
        manifest["io_library_sha256"]=sha(HERE/"libattention_io.so")
    (HERE/"build_results.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(cpp),flush=True)
    if not cpp["pass"]:
        sys.stderr.write(proc.stderr.decode(errors="replace"))
        raise SystemExit("C++ build gate failed")
if __name__=="__main__": main()
