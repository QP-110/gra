from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results_v2'
DATA = ROOT / 'data'
OUT = ROOT / 'analysis_outputs'
FIG = ROOT / 'analysis_outputs' / 'figures'


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]

def read_labels(dataset):
    p = DATA / dataset / 'test_blind.csv'
    with p.open(encoding='utf-8-sig', newline='') as f:
        return {(r['left_id'], r['right_id']): int(r['label']) for r in csv.DictReader(f)}

def metric(rows, labels):
    pred = {(r['left_id'],r['right_id']) for r in rows if bool(r.get('predicted_match', r.get('pred', False)))}
    truth = {k for k,v in labels.items() if v == 1}
    tp=len(pred & truth); fp=len(pred-truth); fn=len(truth-pred)
    p=tp/max(1,tp+fp); rec=tp/max(1,tp+fn); f1=2*p*rec/max(1e-12,p+rec)
    return {'f1':f1,'precision':p,'recall':rec,'tp':tp,'fp':fp,'fn':fn}

def paired_bootstrap(a,b,labels,B=2000,seed=42):
    keys=sorted(({(x['left_id'],x['right_id']) for x in a} | {(x['left_id'],x['right_id']) for x in b} | {k for k,v in labels.items() if v==1}))
    pa={(x['left_id'],x['right_id']):bool(x.get('predicted_match',x.get('pred',False))) for x in a}
    pb={(x['left_id'],x['right_id']):bool(x.get('predicted_match',x.get('pred',False))) for x in b}
    y=np.array([1 if labels.get(k,0)==1 else 0 for k in keys],dtype=np.int8); xa=np.array([pa.get(k,False) for k in keys],dtype=np.int8); xb=np.array([pb.get(k,False) for k in keys],dtype=np.int8)
    rng=np.random.default_rng(seed); vals={m:[] for m in ('f1','precision','recall')}
    def calc(x, yy):
        tp=np.sum((x==1)&(yy==1)); fp=np.sum((x==1)&(yy==0)); fn=np.sum((x==0)&(yy==1)); p=tp/max(1,tp+fp); r=tp/max(1,tp+fn); return np.array([2*p*r/max(1e-12,p+r),p,r])
    for _ in range(B):
        ix=rng.integers(0,len(keys),len(keys)); d=calc(xa[ix],y[ix])-calc(xb[ix],y[ix])
        for m,v in zip(vals,d): vals[m].append(float(v))
    out={}
    for i,m in enumerate(vals):
        ar=np.asarray(vals[m]); out[m]={'delta':float(calc(xa,y)[i]-calc(xb,y)[i]),'ci95':[float(np.quantile(ar,.025)),float(np.quantile(ar,.975))],'crosses_zero':bool(np.quantile(ar,.025)<=0<=np.quantile(ar,.975)),'n_pairs':len(keys),'B':B,'seed':seed}
    return out

def token_latency(path):
    rows=read_jsonl(path); keys=('in_tok','out_tok','latency_ms')
    out={'n':len(rows),'status':dict(Counter(str(r.get('status','missing')).split(':',1)[0] for r in rows))}
    for k in keys:
        x=np.array([float(r.get(k,0)) for r in rows]); out[k]={'mean':float(x.mean()),'p50':float(np.quantile(x,.50)),'p95':float(np.quantile(x,.95)),'p99':float(np.quantile(x,.99)),'max':float(x.max()),'quantile_method':'numpy.quantile(method=linear)'}
    return out

def compact(s,n=84):
    s=' '.join(str(s).split())
    return s if len(s)<=n else s[:n-1]+'…'

def case_study(dataset, names):
    labels=read_labels(dataset); base=RESULTS/names
    ours=read_jsonl(base/'predictions_Ours_full.jsonl'); union=read_jsonl(base/'deepseek_union_predictions.jsonl')
    left={r['id']:r.get('payload','') for r in csv.DictReader((DATA/dataset/'left.csv').open(encoding='utf-8-sig'))}
    right={r['id']:r.get('payload','') for r in csv.DictReader((DATA/dataset/'right.csv').open(encoding='utf-8-sig'))}
    rows=[]
    for r in ours:
        k=(r['left_id'],r['right_id']); y=labels.get(k); pred=bool(r.get('predicted_match',False)); route=r.get('route','')
        if y is None: continue
        if route=='reject' and y==1 and not pred: typ='FN_auto_reject'
        elif route in ('review','accept') and pred and y==0:
            typ='FP_deepseek' if route=='review' else 'FP_auto_accept'
        elif route=='reject' and y==0 and not pred: typ='TN_auto_reject'
        else: continue
        rows.append({'dataset':dataset,'type':typ,'left_id':k[0],'right_id':k[1],'label':y,'route':route,'left':compact(left.get(k[0],'')),'right':compact(right.get(k[1],''))})
    # deterministic representative order by category then IDs
    chosen=[]
    # Keep one representative from each available category in this dataset.
    for typ in ('FN_auto_reject','FP_deepseek','TN_auto_reject'):
        candidates=[x for x in rows if x['type']==typ]
        if candidates: chosen.append(candidates[0])
    return chosen

def variant_rows(ds):
    names=['B0_raw_all_llm','B1_raw_calibrated_route','B2_cal_uncalibrated_route','B3_cal_no_llm','Ours_full']
    out=[]
    for n in names:
        d=json.loads((RESULTS/ds/'summary_v2.json').read_text(encoding='utf-8'))['variants'][n]
        out.append({'dataset':ds,'variant':n.split('_')[0] if n!='Ours_full' else 'Ours',**{k:d.get(k) for k in ('tp','fp','fn','auto_reject_count','review_count','auto_accept_count','f1','precision','recall')}})
    return out

def save_fig_error(rows,path):
    labels=['TP','FP','FN','AutoReject']; x=np.arange(5); w=.18; fig,axs=plt.subplots(1,2,figsize=(11,4.4),dpi=220)
    for ax,ds in zip(axs,['dblp_acm_test_deepseek','paws_test_deepseek']):
        rr=[r for r in rows if r['dataset']==ds];
        for i,k in enumerate(labels): ax.bar(x+(i-1.5)*w,[r[k.lower()] if k!='AutoReject' else r['auto_reject_count'] for r in rr],w,label=k)
        ax.set_title('DBLP–ACM' if ds.startswith('dblp') else 'PAWS'); ax.set_xticks(x,['B0','B1','B2','B3','Ours']); ax.set_ylabel('Pair count'); ax.grid(axis='y',alpha=.25)
    axs[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(path); plt.close(fig)

def save_fig_latency(stats,path):
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),dpi=220)
    for ds,color in [('dblp_acm_test_deepseek','#1f77b4'),('paws_test_deepseek','#d62728')]:
        rows=read_jsonl(RESULTS/ds/'deepseek_union_predictions.jsonl'); lat=np.sort([r.get('latency_ms',0) for r in rows if r.get('latency_ms',0)>0]); axs[0].plot(lat,np.arange(1,len(lat)+1)/len(lat),label='DBLP–ACM' if ds.startswith('dblp') else 'PAWS',color=color)
        tok=np.array([r.get('in_tok',0) for r in rows]); axs[1].hist(tok,bins=30,alpha=.45,label='DBLP–ACM' if ds.startswith('dblp') else 'PAWS',color=color)
    axs[0].set_xlabel('Latency (ms)'); axs[0].set_ylabel('CDF'); axs[1].set_xlabel('Input tokens'); axs[1].set_ylabel('Count'); axs[0].legend(); axs[1].legend(); axs[0].grid(alpha=.25); fig.tight_layout(); fig.savefig(path); plt.close(fig)

def save_fig_pet(summary_path,path):
    d=json.loads(summary_path.read_text(encoding='utf-8')); fig,ax=plt.subplots(figsize=(7,4.5),dpi=220)
    for seed in d['protocol']['seeds']:
        q=next(x for x in d['per_seed'] if x['seed']==seed); a=q['calibrated_full']['audit']; hist=a['train_cal_r10_history']; ax.plot(np.arange(1,len(hist)+1),hist,label=f'seed {seed}',lw=1.5); be=a.get('best_epoch');
        if be: ax.scatter([be],[hist[be-1]],s=24)
    ax.set_xlabel('Epoch'); ax.set_ylabel('train_cal Recall@10'); ax.set_title('Pet calibrated full convergence'); ax.grid(alpha=.25); ax.legend(fontsize=8,ncol=2); fig.tight_layout(); fig.savefig(path); plt.close(fig)

def save_fig_bins(path):
    files=[('DBLP–ACM','dblp_acm_test_deepseek','calibration_diagnostics','bins_after'),('PAWS','paws_test_deepseek','calibration_diagnostics','bins_after'),('Pet','pet_test_blind_frozen','calibration_diagnostics','bins_calibrated_platt')]
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),dpi=220)
    for ax,(title,ds,sec,key) in zip(axs,files):
        d=json.loads((RESULTS/ds/('summary_v2.json' if ds!='pet_test_blind_frozen' else 'summary_pet_test_blind.json')).read_text(encoding='utf-8')); bins=d[sec][key]; x=np.arange(len(bins)); ax.bar(x,[b['count'] for b in bins],color='#5dade2'); ax.set_title(title); ax.set_xlabel('Confidence bin'); ax.set_ylabel('Samples'); ax.set_xticks(x,[f"{b['bin_lo']:.1f}" for b in bins],rotation=45)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bootstrap',type=int,default=2000); args=ap.parse_args(); OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    summary={}; all_rows=[]
    for ds in ['dblp_acm_test_deepseek','paws_test_deepseek']:
        labels=read_labels('dblp_acm_join' if ds.startswith('dblp') else 'paws_join'); base=RESULTS/ds
        b0=read_jsonl(base/'predictions_B0_raw_all_llm.jsonl'); b1=read_jsonl(base/'predictions_B1_raw_calibrated_route.jsonl'); ours=read_jsonl(base/'predictions_Ours_full.jsonl')
        summary[ds]={'bootstrap_ours_vs_b0':paired_bootstrap(ours,b0,labels,args.bootstrap,42),'bootstrap_ours_vs_b1':paired_bootstrap(ours,b1,labels,args.bootstrap,42),'latency_tokens':token_latency(base/'deepseek_union_predictions.jsonl')}
        all_rows += variant_rows(ds)
    # Four unique pairs cover both datasets and the required FN, DeepSeek FP,
    # and automatically rejected TN modes. Keep at most one row per pair.
    case_rows=case_study('dblp_acm_join','dblp_acm_test_deepseek')+case_study('paws_join','paws_test_deepseek')
    seen=set(); summary['case_study']=[]
    for row in case_rows:
        key=(row['dataset'],row['left_id'],row['right_id'])
        if key not in seen and len(summary['case_study'])<5:
            seen.add(key); summary['case_study'].append(row)
    summary['variants']=all_rows
    (OUT/'ch5_analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'case_study.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','type','left_id','right_id','label','route','left','right']); w.writeheader(); w.writerows(summary['case_study'])
    save_fig_error(all_rows,FIG/'fig5-v2-error-decomp-bars.png'); save_fig_latency(summary,FIG/'fig5-v2-deepseek-latency-cdf.png'); save_fig_pet(RESULTS/'pet_ablation_5seeds'/'ablation_summary.json',FIG/'fig5-v2-pet-5seed-curves.png'); save_fig_bins(FIG/'fig5-v2-cal-bin-counts.png')
    print(json.dumps({'analysis':str(OUT/'ch5_analysis.json'),'case':str(OUT/'case_study.csv'),'figures':[str(FIG/x) for x in ['fig5-v2-error-decomp-bars.png','fig5-v2-deepseek-latency-cdf.png','fig5-v2-pet-5seed-curves.png','fig5-v2-cal-bin-counts.png']]},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
