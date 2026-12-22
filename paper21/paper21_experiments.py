"""Paper 21 experiments: Kannada-English offensive-language detection on public DravidianCodeMix data.
Binary = offensive (labels 1-4) vs not (labels 0 and 5).
Systems: TF-IDF baselines | fine-tuned MuRIL / IndicBERT / XLM-R | Gemini zero-shot | Gemini few-shot | MA-4 (4 agents) + ablations.
Colab: pip install google-genai datasets transformers accelerate scikit-learn torch ; GEMINI_API_KEY in Colab Secrets.
Run parts separately:  --part tfidf | encoders | llm | all     (--dry runs the LLM parts with a mock model, no API)
"""
import os,re,json,time,argparse,random,collections
import numpy as np
LABELS=["Not_offensive","Offensive_Untargetede","Offensive_Targeted_Insult_Individual","Offensive_Targeted_Insult_Group","Offensive_Targeted_Insult_Other","not-Kannada"]
DEF={"Not_offensive":"no offensive content","Offensive_Untargetede":"offensive or profane but not aimed at anyone","Offensive_Targeted_Insult_Individual":"insult aimed at one person","Offensive_Targeted_Insult_Group":"insult aimed at a group (gender, caste, religion, etc.)","Offensive_Targeted_Insult_Other":"targeted offence aimed at something else (e.g. an organisation or event)","not-Kannada":"text is not Kannada (neither Kannada script nor romanised Kannada)"}
def load_data(a):
    from sklearn.model_selection import train_test_split
    if a.train_csv:
        import pandas as pd
        tr=pd.read_csv(a.train_csv); te=pd.read_csv(a.test_csv)
        f=lambda d:(list(d.text),[LABELS.index(x) if isinstance(x,str) else int(x) for x in d.label])
        return f(tr),f(te)
    from datasets import load_dataset
    d=load_dataset('community-datasets/offenseval_dravidian','kannada')
    X=list(d['train']['text']); y=list(d['train']['label']); Xt=list(d['validation']['text']); yt=list(d['validation']['label'])
    return (X,y),(Xt,yt)
def metrics(y,p,boot=1000,seed=13):
    from sklearn.metrics import f1_score,recall_score
    y=np.array(y);p=np.array(p); yb=np.isin(y,[1,2,3,4]).astype(int); pb=np.isin(p,[1,2,3,4]).astype(int)
    m=dict(binary_macro_f1=f1_score(yb,pb,average='macro'),six_macro_f1=f1_score(y,p,average='macro',labels=range(6),zero_division=0),six_weighted_f1=f1_score(y,p,average='weighted',zero_division=0),
           target_macro_f1=f1_score(y[(y>=2)&(y<=4)],p[(y>=2)&(y<=4)],average='macro',labels=[2,3,4],zero_division=0))
    rec=recall_score(y,p,average=None,labels=range(6),zero_division=0); m['recall_per_class']=[round(float(x),3) for x in rec]
    rng=np.random.default_rng(seed); n=len(y); bs=[]
    for _ in range(boot):
        i=rng.integers(0,n,n); bs.append(f1_score(yb[i],pb[i],average='macro'))
    m['binary_macro_f1_ci95']=[round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)]
    return {k:(round(float(v),3) if not isinstance(v,list) else v) for k,v in m.items()}
# ---------- TF-IDF
def norm_rule(s):
    s=re.sub(r'(.)\1{2,}',r'\1\1',s.lower()); s=re.sub(r'[^\w\s\u0C80-\u0CFF]',' ',s); return re.sub(r'\s+',' ',s).strip()
def run_tfidf(tr,te,out):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import make_pipeline,make_union
    res={}
    for name,vec,clf,nm in [("Word TF-IDF + LR (raw)",lambda:TfidfVectorizer(ngram_range=(1,2),min_df=2),lambda:LogisticRegression(max_iter=2000,class_weight='balanced'),False),
        ("Char TF-IDF + LR (raw)",lambda:TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2),lambda:LogisticRegression(max_iter=2000,class_weight='balanced'),False),
        ("Char TF-IDF + LR (norm.)",lambda:TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2),lambda:LogisticRegression(max_iter=2000,class_weight='balanced'),True),
        ("Char+word TF-IDF + SVM (norm.)",lambda:make_union(TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2),TfidfVectorizer(ngram_range=(1,2),min_df=2)),lambda:LinearSVC(class_weight='balanced'),True)]:
        f=(lambda s:[norm_rule(x) for x in s]) if nm else (lambda s:list(s))
        pipe=make_pipeline(vec(),clf()); pipe.fit(f(tr[0]),tr[1]); p=pipe.predict(f(te[0])); res[name]=metrics(te[1],p); print(name,res[name])
    json.dump(res,open(f'{out}/tfidf.json','w'),indent=1); return res
# ---------- encoders
def run_encoders(tr,te,out,seeds):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
    from sklearn.model_selection import train_test_split
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    Xtr,Xdv,ytr,ydv=train_test_split(tr[0],tr[1],test_size=0.1,stratify=tr[1],random_state=13)
    cnt=np.bincount(ytr,minlength=6); w=torch.tensor(len(ytr)/(6*np.maximum(cnt,1)),dtype=torch.float).to(dev)
    models={"MuRIL":"google/muril-base-cased","IndicBERT":"ai4bharat/IndicBERTv2-MLM-only","XLM-R-base":"xlm-roberta-base"}; res={}
    for name,mid in models.items():
        runs=[]
        for sd in seeds:
            torch.manual_seed(sd); random.seed(sd); np.random.seed(sd)
            tok=AutoTokenizer.from_pretrained(mid); mdl=AutoModelForSequenceClassification.from_pretrained(mid,num_labels=6).to(dev)
            enc=lambda X:tok(X,truncation=True,max_length=128,padding=True,return_tensors='pt')
            opt=torch.optim.AdamW(mdl.parameters(),lr=2e-5); steps=5*((len(Xtr)+15)//16); sch=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
            def predict(X):
                mdl.eval(); P=[]
                with torch.no_grad():
                    for i in range(0,len(X),64): b={k:v.to(dev) for k,v in enc(X[i:i+64]).items()}; P+=mdl(**b).logits.argmax(-1).tolist()
                return P
            from sklearn.metrics import f1_score
            best=(-1,None)
            for ep in range(5):
                mdl.train(); idx=np.random.permutation(len(Xtr))
                for i in range(0,len(idx),16):
                    j=idx[i:i+16]; b={k:v.to(dev) for k,v in enc([Xtr[t] for t in j]).items()}
                    loss=torch.nn.functional.cross_entropy(mdl(**b).logits,torch.tensor([ytr[t] for t in j]).to(dev),weight=w); loss.backward(); opt.step(); sch.step(); opt.zero_grad()
                f=f1_score(ydv,predict(Xdv),average='macro')
                if f>best[0]: best=(f,predict(te[0]))
            runs.append(metrics(te[1],best[1])); print(name,sd,runs[-1])
        keys=[k for k in runs[0] if not isinstance(runs[0][k],list)]
        res[name]={**{k:round(float(np.mean([r[k] for r in runs])),3) for k in keys},'seeds':len(seeds)}
        res[name]['recall_per_class']=runs[0]['recall_per_class']
    json.dump(res,open(f'{out}/encoders.json','w'),indent=1); return res
# ---------- LLM systems
import threading
from concurrent.futures import ThreadPoolExecutor
WORKERS=8
class LLM:
    def __init__(s,model,dry=False):
        s.dry=dry; s.n=0; s.fail=0; s.lock=threading.Lock(); s.m=model
        if not dry:
            from google import genai; from google.genai import types
            s.t=types; s.c=genai.Client(api_key=os.environ['GEMINI_API_KEY']); s.m=model
    def js(s,prompt,temp=0.0,retries=6):
        with s.lock: s.n+=1
        if s.dry: return {"label":random.choice(LABELS),"normalised":prompt[-40:],"english_gloss":"x","notes":"x","agree":random.random()<.7,"critique":"x","rationale":"x","evidence":[]}
        th=s.t.ThinkingConfig(thinking_level='minimal') if s.m.startswith('gemini-3') else s.t.ThinkingConfig(thinking_budget=0)
        cfg=s.t.GenerateContentConfig(temperature=temp,response_mime_type='application/json',thinking_config=th)
        for a in range(retries):
            try:
                o=json.loads(s.c.models.generate_content(model=s.m,contents=prompt,config=cfg).text); return o if isinstance(o,dict) else {}
            except Exception as e:
                if not getattr(s,'_shown',False): s._shown=True; print('LLM error (first shown):',repr(e)[:300],flush=True)
                time.sleep(min(30,2**(a+1)))
        with s.lock: s.fail+=1
        return {}
DEFS="\n".join(f"- {k}: {v}" for k,v in DEF.items())
def p_classify(c,extra=""): return f"Classify this Kannada-English (code-mixed, possibly romanised) social media comment into exactly one label.\nLabels:\n{DEFS}\n{extra}\nComment: {c}\nReturn JSON {{\"label\": one of the label names, \"evidence\": [words copied from the comment]}}."
def lab(o): l=o.get('label'); return LABELS.index(l) if l in LABELS else 0
def sys_zero(llm,c,**k): return lab(llm.js(p_classify(c)))
def sys_few(llm,c,shots,**k):
    ex="\n".join(f"Comment: {t}\nLabel: {LABELS[y]}" for t,y in shots); return lab(llm.js(p_classify(c,"Labelled examples:\n"+ex+"\n")))
def ma4(llm,c,N=True,C=True,V=True,m=3,**k):
    views=c; gloss=""; note=""
    if N:
        o=llm.js(f"Comment (Kannada in Kannada script and/or romanised Kannada, plus English): {c}\nReturn JSON {{\"normalised\": comment with romanised Kannada rewritten in Kannada script, elongations reduced, emoji glossed, \"english_gloss\": short English translation}}")
        views=f"original: {c}\nnormalised: {o.get('normalised',c)}\nenglish gloss: {o.get('english_gloss','')}"
    if C:
        o=llm.js(f"{views}\nExplain in 1-2 sentences any idioms, kinship terms, euphemisms or slang with implied meaning, and who it is aimed at. Do NOT decide whether it is offensive. Return JSON {{\"notes\": str}}"); note="Context note: "+str(o.get('notes',''))
    votes=[lab(llm.js(p_classify(views+"\n"+note),temp=0.7)) for _ in range(m)]
    y=collections.Counter(votes).most_common(1)[0][0]; flagged=False
    if V:
        o=llm.js(f"Check this decision. Comment: {views}\nProposed label: {LABELS[y]}\nLabels:\n{DEFS}\nConsider whether it is counter-speech, a quotation, affectionate use, a different target, or not Kannada. Return JSON {{\"agree\": true/false, \"critique\": str, \"label\": the label you think is correct}}")
        if not o.get('agree',True):
            y2=lab(llm.js(p_classify(views+"\n"+note,f"A reviewer criticised the label {LABELS[y]}: {o.get('critique','')}\n"),temp=0.0)); flagged=(y2!=y); y=y2
    return y,flagged,collections.Counter(votes)[y]/m
def run_llm(tr,te,out,model,n_sub,dry,limit):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel
    llm=LLM(model,dry); X,y=te; 
    if limit: X,y=X[:limit],y[:limit]
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4)).fit(tr[0]); A=vec.transform(tr[0])
    def shots(c,k=8): s=linear_kernel(vec.transform([c]),A)[0]; return [(tr[0][i],tr[1][i]) for i in np.argsort(-s)[:k]]
    res={}; 
    def evalsys(name,fn,idx):
        t0=time.time(); c0=llm.n; f0=llm.fail; P=[]; extra=[]
        with ThreadPoolExecutor(WORKERS) as ex: R=list(ex.map(lambda i:fn(X[i]),idx))
        for r in R:
            if isinstance(r,tuple): P.append(r[0]); extra.append(r[1:])
            else: P.append(r)
        m=metrics([y[i] for i in idx],P,boot=300); m['n']=len(idx); m['llm_calls_per_comment']=round((llm.n-c0)/len(idx),2); m['wall_sec_per_comment_parallel']=round((time.time()-t0)/len(idx),2); m['llm_failed_calls']=llm.fail-f0
        if llm.fail-f0>0.02*(llm.n-c0): print(f'WARNING: many failed LLM calls in {name} - results unreliable (quota or rate limit?)')
        if extra: m['revised_by_verifier_rate']=round(float(np.mean([e[0] for e in extra])),3); m['mean_self_consistency']=round(float(np.mean([e[1] for e in extra])),3)
        res[name]=m; print(name,m); json.dump(res,open(f'{out}/llm.json','w'),indent=1); json.dump(dict(zip(['idx','pred'],[list(idx),P])),open(f"{out}/pred_{re.sub('[^A-Za-z0-9]','_',name)}.json",'w'))
    allidx=list(range(len(X))); rng=random.Random(13); sub=sorted(rng.sample(allidx,min(n_sub,len(allidx))))
    evalsys('LLM zero-shot',lambda c:sys_zero(llm,c),allidx)
    evalsys('LLM few-shot (k=8)',lambda c:sys_few(llm,c,shots(c)),allidx)
    evalsys('MA-4 (ours)',lambda c:ma4(llm,c),allidx)
    for nm,kw in [('MA-4 on subset',{}),('-N (no normalisation)',dict(N=False)),('-C (no cultural context)',dict(C=False)),('-V (no verification)',dict(V=False))]:
        evalsys(nm,lambda c,kw=kw:ma4(llm,c,**kw),sub)
    return res
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--part',default='all'); ap.add_argument('--out',default='results21'); ap.add_argument('--model',default='gemini-3.5-flash-lite'); ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--train_csv'); ap.add_argument('--test_csv'); ap.add_argument('--seeds',default='13,42,7'); ap.add_argument('--subset',type=int,default=300); ap.add_argument('--dry',action='store_true'); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--mock',action='store_true')
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); WORKERS=a.workers
    if a.mock:  # offline test with random data
        rng=random.Random(1); W=['super','bekku','nimma','kelasa','chennagide','bad','tale','hodi','nanna','movie','ಒಳ್ಳೆಯ','ಕೆಟ್ಟ']
        mk=lambda n:([' '.join(rng.choices(W,k=6)) for _ in range(n)],[rng.choice(range(6)) for _ in range(n)]); tr,te=mk(300),mk(60)
    else: tr,te=load_data(a)
    print('train',len(tr[0]),'test',len(te[0]),'label counts',collections.Counter(te[1]))
    if a.part in('tfidf','all'): run_tfidf(tr,te,a.out)
    if a.part in('encoders','all'): run_encoders(tr,te,a.out,[int(s) for s in a.seeds.split(',')])
    if a.part in('llm','all'): run_llm(tr,te,a.out,a.model,a.subset,a.dry,a.limit)
