"""Strict val-select thresholded Cross-Encoder baseline."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results_v2/cross_encoder_baseline"

def read_csv(path):
 import csv
 with path.open(encoding='utf-8-sig',newline='') as f:return {(str(r['left_id']),str(r['right_id'])):int(r['label']) for r in csv.DictReader(f)}
def rows(path):
 return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def textmap(path):
 import csv
 with path.open(encoding='utf-8-sig',newline='') as f:return {str(r['id']):r['payload'] for r in csv.DictReader(f)}
def f1(pred,y):
 p=np.asarray(pred,dtype=bool); y=np.asarray(y,dtype=bool);tp=int(np.sum(p&y));fp=int(np.sum(p&~y));fn=int(np.sum(~p&y));pr=tp/(tp+fp) if tp+fp else 0.;re=tp/(tp+fn) if tp+fn else 0.;return 2*pr*re/(pr+re) if pr+re else 0.,pr,re,tp,fp,fn
def bootstrap(a,b,y,n=2000,seed=42):
 rng=np.random.default_rng(seed);a=np.asarray(a);b=np.asarray(b);y=np.asarray(y);d=[]
 for _ in range(n):
  ix=rng.integers(0,len(y),len(y));d.append(f1(a[ix],y[ix])[0]-f1(b[ix],y[ix])[0])
 return [float(np.quantile(d,.025)),float(np.quantile(d,.975))]
def main():
 from sentence_transformers import CrossEncoder
 ap=argparse.ArgumentParser();ap.add_argument('--model',default='cross-encoder/ms-marco-MiniLM-L-6-v2');args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 model=CrossEncoder(args.model,device='cpu')
 datasets={'dblp_acm':ROOT/'data/dblp_acm_join','paws':ROOT/'data/paws_join'}; allout={"status":"completed","model":args.model,"protocol":{"label_blind_enforced":True,"threshold_selection":"val_select_only","test_labels_read_after_prediction_jsonl_sha256":True,"bootstrap":{"n_boot":2000,"seed":42}},"datasets":{}}
 for name,d in datasets.items():
  lm=textmap(d/'left.csv');rm=textmap(d/'right.csv');val=rows(ROOT/f'results_v2/{"dblp_acm_val_mock" if name=="dblp_acm" else "paws_val_mock"}/predictions_B2_cal_uncalibrated_route.jsonl');test=rows(ROOT/f'results_v2/{"dblp_acm_test_deepseek" if name=="dblp_acm" else "paws_test_deepseek"}/predictions_B2_cal_uncalibrated_route.jsonl');vtruth=read_csv(d/'val_select.csv')
  def score(items):
   pairs=[(lm[str(x['left_id'])],rm[str(x['right_id'])]) for x in items]; scores=[]; lat=[]; t0=time.perf_counter()
   for pair in pairs:
    t=time.perf_counter();scores.append(float(model.predict([pair],show_progress_bar=False,batch_size=1)[0]));lat.append((time.perf_counter()-t)*1000)
   return np.asarray(scores,dtype=float),time.perf_counter()-t0,np.asarray(lat,dtype=float)
  vs,vt,vlat=score(val);vy=np.asarray([vtruth.get((str(x['left_id']),str(x['right_id'])),0) for x in val])
  candidates=np.unique(np.r_[np.linspace(float(vs.min()),float(vs.max()),100),vs]);best=(-1,None)
  for tau in candidates:
   m=f1(vs>=tau,vy)
   if m[0]>best[0]:best=(m[0],float(tau))
  ts,tt,tlat=score(test);pred=ts>=best[1]
  predpath=OUT/f'{name}_test_scores.jsonl';
  with predpath.open('w',encoding='utf-8') as f:
   for x,s,p in zip(test,ts,pred):f.write(json.dumps({"left_id":x['left_id'],"right_id":x['right_id'],"score":float(s),"predicted_match":bool(p)},ensure_ascii=False)+"\n")
  sha=hashlib.sha256(predpath.read_bytes()).hexdigest(); ttruth=read_csv(d/'test_blind.csv');ty=np.asarray([ttruth.get((str(x['left_id']),str(x['right_id'])),0) for x in test]);m=f1(pred,ty); b2=rows(ROOT/f'results_v2/{"dblp_acm_test_deepseek" if name=="dblp_acm" else "paws_test_deepseek"}/predictions_B2_cal_uncalibrated_route.jsonl');b3=rows(ROOT/f'results_v2/{"dblp_acm_test_deepseek" if name=="dblp_acm" else "paws_test_deepseek"}/predictions_B3_cal_no_llm.jsonl');b2p=np.asarray([x.get('predicted_match',False) for x in b2],bool);b3p=np.asarray([x.get('predicted_match',False) for x in b3],bool);ci2=bootstrap(pred,b2p,ty);ci3=bootstrap(pred,b3p,ty)
  allout['datasets'][name]={"candidate_counts":{"val_select":len(val),"test_blind":len(test)},"tau_ce":best[1],"val_select_f1":best[0],"test_blind":{"f1":m[0],"precision":m[1],"recall":m[2],"tp":m[3],"fp":m[4],"fn":m[5],"wall_clock_s":tt,"mean_latency_ms":float(np.mean(tlat)),"p50_latency_ms":float(np.percentile(tlat,50)),"p95_latency_ms":float(np.percentile(tlat,95)),"p99_latency_ms":float(np.percentile(tlat,99)),"prediction_jsonl":str(predpath.relative_to(ROOT.parent)),"prediction_sha256":sha,"paired_bootstrap_95ci_vs_B2":ci2,"paired_bootstrap_95ci_vs_B3":ci3}}
 (OUT/'cross_encoder_summary.json').write_text(json.dumps(allout,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(allout,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
