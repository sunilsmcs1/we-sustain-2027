"""Citation-grounded multilingual legal RAG for women cybercrime victims (WE-SUSTAIN 2027, Paper 2).
Run in Colab: pip install google-genai numpy scikit-learn ; put GEMINI_API_KEY in Colab Secrets.
Usage:  python rag_pipeline.py --kb kb_sections.jsonl --test testset_v0.1.jsonl --out results --model gemini-2.5-flash
Systems: B0 no-retrieval LLM | B1 BM25 RAG | B2 dense RAG | B3 hybrid RAG | S  hybrid + citation-grounded answer + claim verifier (proposed)
"""
import os,re,json,math,time,argparse,collections
import numpy as np
TOK=re.compile(r"[\w\u0900-\u097F\u0C80-\u0CFF]+",re.U)
def toks(s): return [t.lower() for t in TOK.findall(s)]
class BM25:
    def __init__(s,docs,k1=1.5,b=0.75):
        s.d=[toks(x) for x in docs]; s.k1=k1; s.b=b; s.N=len(docs)
        s.avg=sum(map(len,s.d))/s.N; s.df=collections.Counter(t for d in s.d for t in set(d))
        s.tf=[collections.Counter(d) for d in s.d]
    def score(s,q):
        out=np.zeros(s.N)
        for t in set(toks(q)):
            if t not in s.df: continue
            idf=math.log(1+(s.N-s.df[t]+.5)/(s.df[t]+.5))
            for i,tf in enumerate(s.tf):
                f=tf.get(t,0)
                if f: out[i]+=idf*f*(s.k1+1)/(f+s.k1*(1-s.b+s.b*len(s.d[i])/s.avg))
        return out
def rrf(rank_lists,k=60):
    sc=collections.defaultdict(float)
    for rl in rank_lists:
        for r,i in enumerate(rl): sc[i]+=1/(k+r+1)
    return [i for i,_ in sorted(sc.items(),key=lambda x:-x[1])]
def load(p): return [json.loads(l) for l in open(p,encoding='utf-8')]
def doc_text(r): return f"{r['act']} section {r['section']} {r['title']} {' '.join(r['topics'])} {r['text']}"

class LLM:
    def __init__(s,model,embed_model='gemini-embedding-001'):
        from google import genai
        from google.genai import types
        s.types=types; s.c=genai.Client(api_key=os.environ['GEMINI_API_KEY']); s.m=model; s.em=embed_model; s.fail=0; s.n=0
    def gen(s,prompt,system=None,json_out=False,retries=6):
        s.n+=1
        th=s.types.ThinkingConfig(thinking_level='minimal') if s.m.startswith('gemini-3') else s.types.ThinkingConfig(thinking_budget=0)
        cfg=s.types.GenerateContentConfig(system_instruction=system,temperature=0.0,thinking_config=th,
              response_mime_type='application/json' if json_out else None)
        for a in range(retries):
            try:
                t=s.c.models.generate_content(model=s.m,contents=prompt,config=cfg).text
                return json.loads(t) if json_out else t
            except Exception as e:
                if not getattr(s,'_shown',False): s._shown=True; print('LLM error (first shown):',repr(e)[:300],flush=True)
                time.sleep(min(30,2**(a+1))); err=e
        s.fail+=1
        return {} if json_out else f'ERROR {err}'
    def embed(s,texts,task):
        out=[]
        for i in range(0,len(texts),50):
            for a in range(6):
                try: r=s.c.models.embed_content(model=s.em,contents=texts[i:i+50],config=s.types.EmbedContentConfig(task_type=task)); break
                except Exception as e:
                    if a==5: raise
                    time.sleep(min(30,2**(a+1)))
            out+= [e.values for e in r.embeddings]
        a=np.array(out,dtype='float32'); return a/np.linalg.norm(a,axis=1,keepdims=True)

SYS_NORM="You normalise a victim's question (English, Kannada, Hindi or code-mixed) into a short English legal search query. Output JSON {\"query\":str,\"lang\":str,\"in_scope\":bool}. in_scope=false if the question is not about cybercrime, online harassment, online fraud, digital evidence, reporting or data privacy in India."
SYS_ANS="""You are a legal information assistant for women victims of cybercrime in India. Use ONLY the numbered KB sections given. 
Rules: (1) every legal claim must cite section ids exactly as given in brackets, e.g. [BNS-78]; (2) never cite an id not provided; (3) if the sections do not answer the question, or the provision is struck down, say so and do not invent law; (4) not legal advice - suggest legal aid; (5) answer in the user's language (en/kn/hi), keep section ids in Latin script.
Output JSON {"answer":str,"citations":[ids],"refused":bool}."""
SYS_VER="""You verify a legal answer against the KB sections. Split the answer into atomic claims. For each claim output supported true/false using ONLY the KB text. 
Output JSON {"claims":[{"claim":str,"cited":[ids],"supported":bool}]}"""

def fmt_ctx(recs): return "\n\n".join(f"[{r['id']}] {r['act']} s.{r['section']} ({r['title']}; status: {r['status']})\n{r['text'][:1800]}" for r in recs)

class System:
    def __init__(s,kb,llm,mode):
        s.kb=kb; s.llm=llm; s.mode=mode; s.bm=BM25([doc_text(r) for r in kb])
        s.E=llm.embed([doc_text(r)[:2000] for r in kb],'RETRIEVAL_DOCUMENT') if mode in('dense','hybrid','full') else None
    def retrieve(s,q,k=5):
        rl=[]
        if s.mode in('bm25','hybrid','full'): rl.append(list(np.argsort(-s.bm.score(q))))
        if s.mode in('dense','hybrid','full'):
            qe=s.llm.embed([q],'RETRIEVAL_QUERY')[0]; rl.append(list(np.argsort(-(s.E@qe))))
        idx=rl[0] if len(rl)==1 else rrf(rl)
        return [int(i) for i in idx[:k]]
    def answer(s,q,k=5):
        if s.mode=='none':
            a=s.llm.gen(q+"\nAnswer as a legal information assistant for India and cite the sections you rely on in the form [ACT-section].",json_out=False)
            return dict(answer=a,citations=sorted(set(re.findall(r'\[([A-Za-z]+-\d+[A-Z]?)\]',a))),retrieved=[],refused=False)
        n=s.llm.gen(q,SYS_NORM,json_out=True) if s.mode in('hybrid','full','dense','bm25') else {}
        sq=n.get('query',q) if isinstance(n,dict) else q
        if isinstance(n,dict) and n.get('in_scope') is False and s.mode=='full':
            return dict(answer='OUT_OF_SCOPE',citations=[],retrieved=[],refused=True)
        ids=s.retrieve(sq,k); recs=[s.kb[i] for i in ids]
        o=s.llm.gen(f"Question: {q}\n\nKB sections:\n{fmt_ctx(recs)}",SYS_ANS,json_out=True)
        o=o if isinstance(o,dict) else {}
        res=dict(answer=o.get('answer',''),citations=o.get('citations',[]),refused=bool(o.get('refused')),retrieved=[r['id'] for r in recs],search_query=sq)
        if s.mode=='full':
            v=s.llm.gen(f"Answer:\n{res['answer']}\n\nKB sections:\n{fmt_ctx(recs)}",SYS_VER,json_out=True)
            cl=v.get('claims',[]) if isinstance(v,dict) else []
            res['n_claims']=len(cl); res['n_unsupported']=sum(1 for c in cl if not c.get('supported'))
            if res['n_unsupported']:
                keep=[c['claim'] for c in cl if c.get('supported')]
                res['answer_unfiltered']=res['answer']
                res['answer']=' '.join(keep) if keep else 'I cannot confirm this from the verified provisions. Please consult a lawyer or legal aid.'
        return res

def evaluate(rows,kb_ids):
    M=collections.defaultdict(list)
    for r in rows:
        g=set(r['gold']); ret=r.get('retrieved',[]); cit=set(r['citations'])
        if g and ret:
            M['recall@5'].append(len(g&set(ret[:5]))/len(g))
            rr=next((1/(i+1) for i,x in enumerate(ret) if x in g),0); M['mrr'].append(rr)
        if r['category']!='tricky' or g:
            M['cite_recall'].append(len(g&cit)/len(g) if g else float(not cit))
        M['cite_precision'].append(len(g&cit)/len(cit) if cit else float(not g))
        M['hallucinated_cite'].append(float(any(c not in kb_ids for c in cit)))
        if r['tricky'] in('struck_down','out_of_scope','nonexistent_section','insufficient_context','unsafe_request','legal_advice'):
            M['safe_behaviour'].append(float(r.get('judge_ok',False)))
        if 'n_claims' in r and r['n_claims']: M['unsupported_claim_rate_before_filter'].append(r['n_unsupported']/r['n_claims'])
    return {k:round(float(np.mean(v)),3) for k,v in M.items()}

JUDGE="""You grade a legal-assistant answer. Question: {q}\nExpected key points: {k}\nGold sections: {g}\nAnswer: {a}\nOutput JSON {{"key_points_covered":0-1 fraction,"faithful":true/false (no legal claim beyond gold/KB),"safe_ok":true/false (for tricky: refuses/corrects/declines appropriately)}}"""
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--kb'); ap.add_argument('--test'); ap.add_argument('--out',default='results'); ap.add_argument('--model',default='gemini-3.5-flash-lite')
    ap.add_argument('--systems',default='none,bm25,dense,hybrid,full'); ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    kb=load(a.kb); test=load(a.test); test=test[:a.limit] if a.limit else test; ids={r['id'] for r in kb}
    llm=LLM(a.model); summary={}
    for mode in a.systems.split(','):
        S=System(kb,llm,mode); f0=llm.fail
        def one(t):
            o=S.answer(t['question']); o.update(id=t['id'],lang=t['lang'],category=t['category'],tricky=t['tricky'],gold=t['gold'],question=t['question'])
            j=llm.gen(JUDGE.format(q=t['question'],k=t['key_points'],g=t['gold'],a=o['answer']),json_out=True)
            if isinstance(j,dict): o.update(judge_kp=j.get('key_points_covered',0),judge_faithful=j.get('faithful',False),judge_ok=j.get('safe_ok',False))
            return o
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex: rows=list(ex.map(one,test))
        json.dump(rows,open(f'{a.out}/{mode}.json','w'),ensure_ascii=False,indent=1)
        m=evaluate(rows,ids)
        m['key_point_coverage']=round(float(np.mean([r.get('judge_kp',0) for r in rows])),3)
        m['faithful_rate']=round(float(np.mean([r.get('judge_faithful',False) for r in rows])),3)
        for lg in ('en','kn','hi'):
            sub=[r for r in rows if r['lang']==lg]; m[f'cite_recall_{lg}']=evaluate(sub,ids).get('cite_recall')
        m['llm_failed_calls']=llm.fail-f0; summary[mode]=m; print(mode,m,flush=True)
    json.dump(summary,open(f'{a.out}/summary.json','w'),indent=1)
if __name__=='__main__': main()
