import json,glob,sys,statistics as S
root=sys.argv[1]
for name in sys.argv[2:]:
  for task in ["eurosat-acc","cifar100-acc"]:
    for g in ["h0","star"]:
      vs=[];its=[]
      for d in sorted(glob.glob(f"{root}/{task}/artifacts/mt-{name}-{g}*")):
        try:
          L=json.load(open(d+"/stage-13/refinement_log.json")); vs.append(L.get("best_metric")); its.append(len(L.get("iterations",[])))
          if L.get("stop_reason")=="acp_prompt_timeout": print("TIMEOUT",d)
        except Exception as e: vs.append(None)
      ok=[v for v in vs if v is not None]
      print(name,task,g,vs,its, round(S.mean(ok),4) if ok else None)
