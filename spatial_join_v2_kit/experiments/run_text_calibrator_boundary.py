"""Zero-API text calibration boundary check on cached DBLP-ACM and PAWS vectors.

Three seeds compare the historical transductive pool, a train_fit-only
inductive pool, and the transductive pool with the heuristic fn_debiased weight.
All selection/evaluation metrics use val_select only. This is diagnostic and
does not replace the frozen LLM test results.
"""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spatial_join_v2 import apply_calibrator, generate_candidates, train_calibrator

SEEDS=[11,29,47]
DATA={
 "dblp_acm":{"dir":"dblp_acm_join","a":"text_7a78ff903ad88670","b":"text_25f9b95d4e2c16de"},
 "paws":{"dir":"paws_join","a":"text_5c329bf4a0d2beae","b":"text_f03cb5d390814d59"}}
CONFIGS=("transductive_standard","inductive_standard","transductive_fn_debiased")

def read_csv(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def run_dataset(name,cfg):
 d=ROOT/'data'/cfg['dir']; split=json.loads((d/'split_members.json').read_text(encoding='utf8'))
 left=read_csv(d/'left.csv');right=read_csv(d/'right.csv')
 ia={r['id'].strip():i for i,r in enumerate(left)};ib={r['id'].strip():i for i,r in enumerate(right)}
 a=np.load(ROOT/'data/cache_emb'/f"{cfg['a']}.npy");b=np.load(ROOT/'data/cache_emb'/f"{cfg['b']}.npy")
 def positives(s):return {(r['left_id'].strip(),r['right_id'].strip()) for r in read_csv(d/f'{s}.csv') if r['label'].strip()=='1'}
 fit_ids=positives('train_fit');cal_ids=positives('train_cal');val_ids=positives('val_select')
 fit_global={(ia[x],ib[y]) for x,y in fit_ids}
 la=[ia[x] for x in split['train_cal']['left_ids']]; rb=[ib[x] for x in split['train_cal']['right_ids']]
 lmap={v:i for i,v in enumerate(la)};rmap={v:i for i,v in enumerate(rb)}
 cal_local={(lmap[ia[x]],rmap[ib[y]]) for x,y in cal_ids if ia[x] in lmap and ib[y] in rmap}
 fit_left=[ia[x] for x in split['train_fit']['left_ids']];fit_right=[ib[x] for x in split['train_fit']['right_ids']]
 flmap={v:i for i,v in enumerate(fit_left)};frmap={v:i for i,v in enumerate(fit_right)}
 fit_local={(flmap[ia[x]],frmap[ib[y]]) for x,y in fit_ids if ia[x] in flmap and ib[y] in frmap}
 ml=np.asarray([ia[x] for x in split['train_cal']['left_ids']]);mr=np.asarray([ib[x] for x in split['train_cal']['right_ids']])
 cal_mon={(i,j) for i,(x) in enumerate(split['train_cal']['left_ids']) for j,(y) in enumerate(split['train_cal']['right_ids']) if (x,y) in cal_ids}
 per={k:[] for k in CONFIGS}; hashes={}
 for seed in SEEDS:
  for config in CONFIGS:
   kwargs={"seed":seed,"monitor_emb_left":a[ml],"monitor_emb_right":b[mr],"monitor_pos_pairs":cal_mon,
           "epochs":8,"early_stopping_patience":3,"early_stopping":True}
   if config=="inductive_standard":
    kwargs.update(negative_pool_left=a[fit_left],negative_pool_right=b[fit_right],negative_pool_pos_pairs=fit_local,inductive_negative_pool=True)
   elif config=="transductive_fn_debiased":kwargs["fn_debiased"]=True
   model,audit=train_calibrator(a,b,fit_global,**kwargs)
   qa=apply_calibrator(model,a);qb=apply_calibrator(model,b)
   va=[ia[x] for x in split['val_select']['left_ids']];vr=[ib[x] for x in split['val_select']['right_ids']]
   c=generate_candidates(qa[va],qb[vr],qa[va],qb[vr],top_k=5,use_calibrated=True)
   total=len(val_ids);hit=0
   for item in c:
    pair=(left[va[item.left_idx]]['id'].strip(),right[vr[item.right_idx]]['id'].strip())
    hit+=pair in val_ids
   row={"seed":seed,"candidate_count":len(c),"gt_count":total,"candidate_recall":hit/max(1,total),
        "recall_at_k":{},"audit":audit}
   for k in (1,3,5,10,20):
    ck=generate_candidates(qa[va],qb[vr],qa[va],qb[vr],top_k=k,use_calibrated=True)
    row['recall_at_k'][str(k)]=sum((left[va[z.left_idx]]['id'].strip(),right[vr[z.right_idx]]['id'].strip()) in val_ids for z in ck)/max(1,total)
   per[config].append(row)
   hashes[f'{seed}:{config}']={"left":hashlib.sha256(qa.tobytes()).hexdigest(),"right":hashlib.sha256(qb.tobytes()).hexdigest()}
 out={}
 for config,rows in per.items():
  out[config]={"per_seed":rows,"mean_std":{str(k):{"mean":float(np.mean([r['recall_at_k'][str(k)] for r in rows])),"sample_std":float(np.std([r['recall_at_k'][str(k)] for r in rows],ddof=1))} for k in (1,3,5,10,20)}}
 return {"protocol":{"seeds":SEEDS,"configs":CONFIGS,"api_calls":0,"split":"val_select","embedding_cache_sha256":{"left":hashlib.sha256(a.tobytes()).hexdigest(),"right":hashlib.sha256(b.tobytes()).hexdigest()},"epochs_cap":8,"early_stopping_patience":3},"results":out,"calibrated_embedding_hashes":hashes}

def main():
 out={"status":"completed","purpose":"zero-API diagnostic; does not replace frozen LLM test results","datasets":{k:run_dataset(k,v) for k,v in DATA.items()}}
 path=ROOT/'results_v2/text_calibrator_boundary';path.mkdir(parents=True,exist_ok=True)
 target=path/'summary.json'
 if target.exists() and not (path/'summary.pre_rerun.json').exists():(path/'summary.pre_rerun.json').write_bytes(target.read_bytes())
 target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(f'[OK] wrote {target}; API calls=0')
if __name__=='__main__':main()
