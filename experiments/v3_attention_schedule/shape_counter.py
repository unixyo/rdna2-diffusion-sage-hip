"""Cheap shape-count instrumentation for owner-managed Idol profiling.

Usage:
    counter = AttentionShapeCounter()
    sdpa = counter.wrap(make_sdpa(variant), variant)
    # Install sdpa through the benchmark's existing process-local patch.
    # After the complete 50-step run:
    counter.save(out / "attention_shapes.json")

Counts only; does not synchronize the GPU, change tensors, or mutate lab files.
"""
from collections import Counter
from functools import wraps
import json
from pathlib import Path
from threading import Lock

class AttentionShapeCounter:
    def __init__(self):
        self._counts=Counter()
        self._lock=Lock()
    def wrap(self,fn,label):
        @wraps(fn)
        def wrapped(q,k,v,*args,**kwargs):
            key=(str(label),tuple(q.shape),tuple(k.shape),tuple(v.shape),
                 str(q.dtype),tuple(q.stride()),tuple(k.stride()),tuple(v.stride()))
            with self._lock:self._counts[key]+=1
            return fn(q,k,v,*args,**kwargs)
        return wrapped
    def snapshot(self):
        with self._lock:items=self._counts.most_common()
        rows=[]
        for (label,q,k,v,dtype,qs,ks,vs),count in items:
            row={"label":label,"q_shape":list(q),"k_shape":list(k),"v_shape":list(v),
                 "dtype":dtype,"q_stride":list(qs),"k_stride":list(ks),"v_stride":list(vs),"calls":count}
            if len(q)==len(k)==4:
                row["attention_flops_estimate"]=4*q[0]*q[1]*q[2]*k[2]*q[3]*count
            rows.append(row)
        return {"total_calls":sum(self._counts.values()),"rows":rows}
    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(self.snapshot(),indent=2)+"\n")
