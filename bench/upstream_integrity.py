"""Record complete upstream lstat inventory and source SHA; never writes inside labs.

Read-only mount enforcement is the primary protection. This independent inventory
detects names, sizes, metadata, symlink and small source content changes. Large
weights and venv/cache binaries are NOT claimed to be byte-hashed.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, os, stat, subprocess, time
from pathlib import Path

LABS = [Path.home() / "DevSpace" / n for n in
        ("qwen-image-21-rdna2-lab01", "moss-image-rdna2-lab01", "idol-rdna2-lab01")]
SOURCE = {".py", ".hip", ".cpp", ".cc", ".h", ".hpp", ".sh", ".json", ".toml", ".yaml", ".yml", ".md", ".txt", ".csv"}

def snapshot():
    records, summaries = {}, {}
    for lab in LABS:
        n_hash = size_hash = 0
        for root, dirs, files in os.walk(lab, followlinks=False):
            for name in sorted(dirs + files):
                p = Path(root) / name
                s = p.lstat()
                key = lab.name + "/" + str(p.relative_to(lab))
                row = [s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
                if stat.S_ISLNK(s.st_mode):
                    row.append(os.readlink(p))
                elif stat.S_ISREG(s.st_mode) and p.suffix in SOURCE and s.st_size <= 16*1024*1024 and not any(t in p.parts for t in (".venv", ".venv-moss", ".git", "cache", "__pycache__")):
                    row.append(hashlib.sha256(p.read_bytes()).hexdigest())
                    n_hash += 1
                    size_hash += s.st_size
                records[key] = row
        git = subprocess.run(["git", "-C", str(lab), "status", "--porcelain=v1", "-uno"], capture_output=True, text=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))
        summaries[lab.name] = {"entries": sum(k.startswith(lab.name+"/") for k in records), "sha256_files": n_hash, "sha256_bytes": size_hash, "git_status": git.stdout, "git_status_rc": git.returncode}
    return {"timestamp":time.time(), "protection":"bwrap upstream read-only binds plus complete lstat inventory; source SHA only, not full weight hashing", "labs":summaries, "records":records}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--save", required=True)
    p.add_argument("--compare")
    a=p.parse_args()
    out=Path(a.save); out.parent.mkdir(parents=True, exist_ok=True)
    data=snapshot()
    if a.compare:
        with gzip.open(a.compare,"rt") as f: previous=json.load(f)
        old=previous["records"]; new=data["records"]
        added=sorted(new.keys()-old.keys()); removed=sorted(old.keys()-new.keys())
        changed=[k for k in old.keys() & new.keys() if old[k] != new[k]]
        data["comparison"]={"added":added,"removed":removed,"changed":sorted(changed),"unchanged":not(added or removed or changed)}
    with gzip.open(out,"wt") as f: json.dump(data,f,separators=(",",":"))
    summary={k:v for k,v in data.items() if k!="records"}
    summary["manifest"]=str(out)
    summary["manifest_sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix("").with_suffix(".summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    if a.compare and not data["comparison"]["unchanged"]: raise SystemExit(1)
if __name__=="__main__": main()
