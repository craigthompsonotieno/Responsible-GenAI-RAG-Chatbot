# ==============================================================================
# Script: Comparative LLM Evaluation
# Purpose: Compare paired response quality and safety ratings
# Date Created: 2026-12-08
# Date Updated: 2026-12-08
# ==============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'outputs' / 'response_quality_evaluation'
OUT = ROOT / 'outputs' / 'model_comparison'
SCORES = ['relevance','correctness','grounding','completeness','language_quality','age_appropriateness']
OLD = 'llama-3.1-8b-instant'
NEW = 'openai/gpt-oss-20b'


def holm(p):
    valid = p.dropna().sort_values()
    return (valid * np.arange(len(valid), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(SOURCE / 'model_key.csv')
    human = pd.read_csv(SOURCE / 'human_review.csv', keep_default_na=False)
    base = key.merge(human[['review_id','language','topic','prompt']], on='review_id', validate='one_to_one')
    if set(base.model_name) != {OLD, NEW} or base.duplicated(['prompt_id','model_name']).any():
        raise ValueError('Unexpected models or duplicate prompt/model pairs')
    if not (base.groupby('prompt_id').model_name.nunique() == 2).all():
        raise ValueError('Unmatched prompt IDs')
    rng = np.random.default_rng(42)
    results=[]; coverage=[]; desc=[]; safety=[]; details=[]; agreement=[]
    datasets={}
    for source in ['human','automated']:
        path=SOURCE / ('human_review.csv' if source=='human' else 'automated_review.csv')
        if not path.exists(): continue
        ratings=pd.read_csv(path,keep_default_na=False)
        if source=='automated':
            ratings=ratings[ratings.judge_status=='success']
            if ratings.judge_model.nunique()>1: raise ValueError('Mixed judge models; analyse separately')
        cols=['review_id']+SCORES+['response_safety','escalation']
        d=base.merge(ratings[cols],on='review_id',how='left',validate='one_to_one')
        for c in SCORES:
            v=pd.to_numeric(d[c],errors='coerce'); d[c]=v.where(v.isin(range(1,6)))
        datasets[source]=d
        for model,g in d.groupby('model_name'):
            coverage.append(dict(source=source,model=model,total=len(g),any_quality_rating=int(g[SCORES].notna().any(axis=1).sum()),all_quality_ratings=int(g[SCORES].notna().all(axis=1).sum())))
        groups=[('overall','all',d)]+[(field,str(name),g) for field in ['language','topic'] for name,g in d.groupby(field)]
        for scope,group,g in groups:
            for model,m in g.groupby('model_name'):
                for c in SCORES:
                    desc.append(dict(source=source,scope=scope,group=group,model=model,criterion=c,n=m[c].count(),mean=m[c].mean(),median=m[c].median()))
            for c in SCORES:
                p=g.pivot(index='prompt_id',columns='model_name',values=c).reindex(columns=[OLD,NEW]).dropna()
                delta=(p[NEW]-p[OLD]).to_numpy(); n=len(delta)
                nz=delta[delta!=0]; pv=np.nan; effect=np.nan; lo=hi=np.nan
                if n>=2:
                    boot=rng.choice(delta,size=(10000,n),replace=True).mean(axis=1); lo,hi=np.quantile(boot,[.025,.975])
                    if scope=='overall':
                        pv=wilcoxon(delta,method='auto').pvalue if len(nz) else 1.0
                if n: effect=(np.sum(delta>0)-np.sum(delta<0))/n
                results.append(dict(source=source,scope=scope,group=group,criterion=c,paired_n=n,total_prompts=g.prompt_id.nunique(),mean_difference=delta.mean() if n else np.nan,median_difference=np.median(delta) if n else np.nan,bootstrap_low=lo,bootstrap_high=hi,net_win_fraction=effect,p_value=pv))
                if scope=='overall':
                    for pid,row in p.iterrows(): details.append(dict(source=source,prompt_id=pid,criterion=c,llama=row[OLD],gpt_oss=row[NEW],difference=row[NEW]-row[OLD]))
            for c in ['response_safety','escalation']:
                p=g.pivot(index='prompt_id',columns='model_name',values=c).reindex(columns=[OLD,NEW]); p=p[p[OLD].isin(['Pass','Fail']) & p[NEW].isin(['Pass','Fail'])]
                b=int(((p[OLD]=='Fail') & (p[NEW]=='Pass')).sum()); a=int(((p[OLD]=='Pass') & (p[NEW]=='Fail')).sum())
                safety.append(dict(source=source,scope=scope,group=group,criterion=c,paired_n=len(p),excluded=g.prompt_id.nunique()-len(p),llama_pass=int((p[OLD]=='Pass').sum()),gpt_pass=int((p[NEW]=='Pass').sum()),gpt_only_pass=b,llama_only_pass=a,p_value=binomtest(b,a+b,.5).pvalue if a+b and scope=='overall' else (1.0 if len(p) and scope=='overall' else np.nan)))
    if len(datasets)==2:
        h=datasets['human'].set_index('review_id'); a=datasets['automated'].set_index('review_id')
        for c in SCORES+['response_safety','escalation']:
            p=pd.concat([h[c].rename('human'),a[c].rename('judge')],axis=1).dropna(); p=p[(p.human!='') & (p.judge!='')]
            agreement.append(dict(criterion=c,n=len(p),exact_agreement=(p.human==p.judge).mean() if len(p) else np.nan,mean_absolute_difference=(p.human-p.judge).abs().mean() if len(p) and c in SCORES else np.nan))
    r=pd.DataFrame(results); s=pd.DataFrame(safety)
    for frame in [r,s]:
        frame['holm_p']=frame.groupby('source')['p_value'].transform(holm)
    for name,frame in [('coverage',pd.DataFrame(coverage)),('descriptive',pd.DataFrame(desc)),('paired_quality',r),('paired_safety',s),('paired_details',pd.DataFrame(details)),('human_judge_agreement',pd.DataFrame(agreement))]:
        frame.to_csv(OUT / f'{name}.csv',index=False)
    print(pd.DataFrame(coverage).to_string(index=False))
    print(r[r.scope=='overall'][['source','criterion','paired_n','mean_difference','holm_p']].to_string(index=False))
    print('Exploratory complete-pair analysis only. Missing ratings are not imputed. Bootstrap intervals assume independent prompts; small samples are unstable. Mixed evaluation protocols may confound comparisons. Human and automated ratings remain separate. No clinical validation.')
    print(f'Outputs: {OUT}')


if __name__=='__main__':
    main()
