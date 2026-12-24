"""Retunes project.py. Needs HISTORY_FROM=2018 bash refresh.sh first. Copy the winning settings into P0."""
import project as p,json,pandas as pd,numpy as np
mk=json.load(open('site/data.json'))['market']
def frame(m,P,y):
    o=m.project(y,P);n=m.season(y+1);a=[m.season(k).perf.reindex(o.index).fillna(0) for k in(y,y-1)];k=(o.sn>=200)|(m.season(y-1).sn.reindex(o.index).fillna(0)>=300);o['nx']=n.perf.reindex(o.index).fillna(0);o['bk']=pd.concat(a,axis=1).max(axis=1).groupby(o.pos).rank(ascending=False);o=o[k].copy()
    o['p']=m.price(o.proj,o.pos,mk,o.exp>=4);o['a']=m.price(o.nx,o.pos,mk,o.exp>=3);o['y']=y;return o
def ev(m,P,ys):
    R=pd.concat([frame(m,P,y) for y in ys]);S=R[R.bk<=32];nq=S[S.pos!='QB'];H=S[S.inj>=6];rho=np.mean([d[['proj','nx']].corr('spearman').iloc[0,1] for _,d in R.groupby(['y','pos'])]);rs=np.mean([d[['proj','nx']].corr('spearman').iloc[0,1] for _,d in S.groupby('pos')])
    g=lambda d:(round(d.p.mean(),1),round(d.a.mean(),1));return dict(rho=round(rho,3),mae=round((R.p-R.a).abs().mean(),3),rho_star=round(rs,3),mae_star=round((S.p-S.a).abs().mean(),2),young=g(nq[nq.age<=25]),mid=g(nq[nq.age.between(27,30)]),old31=g(nq[nq.age.between(31,33)]),old33=g(nq[nq.age>33]),hurt=g(H),hurt_mae=round((H.p-H.a).abs().mean(),2))
tr=(2020,2021,2022);te=(2023,2024,2025)
def obj(P):
    e=ev(p,P,tr);cal=sum(abs(a-b) for a,b in(e['young'],e['mid'],e['old31'],e['old33'],e['hurt']));return e['mae']+.35*e['mae_star']-3*e['rho']-2*e['rho_star']+.04*cal
if __name__=='__main__':
    P={**p.P0};print('CURRENT test ',ev(p,P,te))
    for rnd in range(2):
        for key,v in dict(agep=(0,.01,.02,.03,.045),age=(.03,.045,.06,.08),yb=(0,.05,.1,.15),st=(0,.25,.5,.75,1),n1=(16,25,32),krole=(3,6,10,20),w2=(.3,.45,.6),w3=(0,.15,.3),q=(.5,.75,1),kr=(300,600,1000)).items():
            sc=[(obj({**P,key:x}),x) for x in v];P[key]=min(sc)[1]
        print(rnd,P)
    print('NEW train',ev(p,P,tr));print('NEW test ',ev(p,P,te));json.dump(P,open('out/params.json','w'))
