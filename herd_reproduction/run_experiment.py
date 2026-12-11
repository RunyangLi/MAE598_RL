"""Run actual matched-budget morphology/control experiments (CUDA 1 preferred)."""
from __future__ import annotations
import os,sys
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"]="1"
    os.execv(sys.executable,[sys.executable,"-s",*sys.argv])
import argparse
from datetime import datetime
from pathlib import Path
import time
from zoneinfo import ZoneInfo
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from walking_utils import resolve_device
from herd.design import RobotHierarchy
from herd.experiment import BASE,run_method,write_json,now


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--task",choices=["ObstacleTraverser-v0"],default="ObstacleTraverser-v0")
    parser.add_argument("--method",choices=["all","herd","wo_c2f"],default="all")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--iterations",type=int,default=12)
    parser.add_argument("--population",type=int,default=10)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--rollout-steps",type=int,default=128)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--minibatches",type=int,default=8)
    parser.add_argument("--hierarchy-size",type=int,default=20000)
    parser.add_argument("--tau",type=float,default=5.)
    parser.add_argument("--branch-factor",type=int,default=16)
    parser.add_argument("--final-eval-episodes",type=int,default=3)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--allow-noncoarse-origin",action="store_true")
    parser.add_argument("--output",type=Path)
    early,_=parser.parse_known_args()
    if early.config:
        import json
        defaults=json.loads(early.config.read_text())
        parser.set_defaults(**defaults)
    args=parser.parse_args()
    for key in ("iterations","population","workers","rollout_steps","epochs","minibatches","hierarchy_size","final_eval_episodes"):
        if getattr(args,key)<1:
            parser.error(f"{key} must be positive")
    stamp=datetime.now(ZoneInfo("America/Phoenix")).strftime("%Y%m%d_%H%M%S_%f")
    args.output=Path(args.output) if args.output else BASE/"outputs"/f"pilot_{stamp}"
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    device=resolve_device(args.device)
    plan={**vars(args),"config":str(args.config) if args.config else None,"output":str(args.output),
          "created_at":now(),"device_resolved":device,
          "training_steps_per_method":args.iterations*args.population*args.workers*args.rollout_steps}
    write_json(args.output/"experiment_plan.json",plan)
    start=time.monotonic()
    hierarchy=None
    if args.method in ("all","herd"):
        hierarchy=RobotHierarchy(size=args.hierarchy_size,seed=args.seed,tau=args.tau,
                                 branch_factor=args.branch_factor,curvature=1.,
                                 cache_path=BASE/"cache"/f"hierarchy_n{args.hierarchy_size}_seed{args.seed}_tau{args.tau}_b{args.branch_factor}.npz")
        diagnostics=hierarchy.diagnostics()
        origin=hierarchy.decode(np.zeros(2)).stats()
        diagnostics["origin_decoded_stats"]=origin
        diagnostics["build_or_cache_load_seconds"]=time.monotonic()-start
        write_json(args.output/"hierarchy_diagnostics.json",diagnostics)
        if origin["group_count"]!=1 and not args.allow_noncoarse_origin:
            raise ValueError("Zero CEM mean decodes to a fine design; consult geometry diagnostics or explicitly allow it")
    methods=("herd","wo_c2f") if args.method=="all" else (args.method,)
    results=[]
    for method in methods:
        results.append(run_method(args,method,args.output/method,hierarchy if method=="herd" else None,device))
    if len(results)==2:
        assert results[0]["training_steps"]==results[1]["training_steps"]
        assert results[0]["initial_policy_sha256"]==results[1]["initial_policy_sha256"]
    write_json(args.output/"suite_summary.json",{"status":"complete","completed_at":now(),"runs":results})
    print(f"Complete: {args.output}",flush=True)


if __name__=="__main__":
    main()
