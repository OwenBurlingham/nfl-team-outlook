"""Expected-going-forward projection: 3 seasons of per-snap production x role x availability."""
import pandas as pd,numpy as np,warnings,functools
warnings.filterwarnings('ignore')
G={'QB':'QB','RB':'RB','WR':'WR','TE':'TE','LT':'OT','RT':'OT','LG':'IOL','RG':'IOL','C':'IOL','ED':'EDGE','IDL':'IDL','LB':'LB','CB':'CB','S':'S'}
FT={'OAK':'LV','SD':'LAC','STL':'LA','LAR':'LA','GNB':'GB','KAN':'KC','LVR':'LV','NOR':'NO','NWE':'NE','SFO':'SF','TAM':'TB','SDG':'LAC'}
INJ={'R01','R04','R05','R48','R47','R27'}   # injured reserve, PUP, non-football injury codes
POS_FIX={'00-0040718':'CB'}   # two-way players: Travis Hunter plays mostly defense
SIDE={p:('defense' if p in('EDGE','IDL','LB','CB','S') else 'offense') for p in set(G.values())}
_c=pd.read_parquet('data/contracts.parquet',columns=['gsis_id','position','year_signed']).dropna(subset=['gsis_id']).sort_values('year_signed').drop_duplicates('gsis_id',keep='last').set_index('gsis_id').position.map(G)
_c.update(pd.Series(POS_FIX))
_pl=pd.read_csv('data/players.csv',low_memory=False).dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id')
_g=pd.read_csv('data/games.csv',low_memory=False);_g=_g[(_g.game_type=='REG')&_g.home_score.notna()]
_adv={k:pd.read_csv(f'data/adv_{k}.csv') for k in('def','pass','rush')}
def zrate(num,den,prior):
    r=(num+prior*num.sum()/max(den.sum(),1))/(den+prior);mu=np.average(r,weights=den+1e-9);return (r-mu)/np.sqrt(np.average((r-mu)**2,weights=den+1e-9))
LINE=.2   # credit for playing on a good line; ol_test.py measures this from new contracts
@functools.lru_cache(None)
def season(y):
    sn=pd.read_csv(f'data/snaps{"26" if y==2026 else y}.csv');sn=sn[sn.game_type=='REG'];last=int(sn.week.max())
    rw=pd.read_csv(f'data/rw{y}.csv',low_memory=False,usecols=['team','status','gsis_id','pfr_id','week','game_type','status_description_abbr']);rw=rw[(rw.game_type=='REG')&(rw.week<=last)&rw.gsis_id.notna()].copy();rw['team']=rw.team.replace(FT)
    inj=pd.read_csv(f'data/inj{y}.csv',low_memory=False);out=set(zip(*inj[inj.report_status.isin(['Out','Doubtful'])][['gsis_id','week']].values.T))
    g=_g[_g.season==y];tw=set(zip(g.home_team.replace(FT),g.week))|set(zip(g.away_team.replace(FT),g.week))
    p2g={v:k for k,v in _pl.pfr_id.dropna().items()};p2g.update(rw.dropna(subset=['pfr_id']).drop_duplicates('pfr_id').set_index('pfr_id').gsis_id)
    sn['gsis_id']=sn.pfr_player_id.map(p2g);sn=sn.dropna(subset=['gsis_id']);sn['pos']=sn.gsis_id.map(_c);sn=sn.dropna(subset=['pos'])
    d=sn.pos.map(SIDE)=='defense';sn['s']=np.where(d,sn.defense_snaps,sn.offense_snaps);sn['pc']=np.where(d,sn.defense_pct,sn.offense_pct)
    pl=sn[sn.s>0];act=set(zip(pl.gsis_id,pl.week))
    a=pl.groupby('gsis_id').agg(sn=('s','sum'),g=('week','nunique'),share=('pc','mean'),team=('team','last'),pfr=('pfr_player_id','last'))
    rw['miss']=[(t,w) in tw and (i,w) not in act and ((s=='RES' and c in INJ) or s in('PUP','NFI') or (y<2022 and s=='RES' and not isinstance(c,str)) or (i,w) in out) for t,w,i,s,c in zip(rw.team,rw.week,rw.gsis_id,rw.status,rw.status_description_abbr)]
    a=a.join(rw[rw.miss].groupby('gsis_id').week.nunique().rename('inj'),how='outer');a['team']=a.team.fillna(rw.sort_values('week').drop_duplicates('gsis_id',keep='last').set_index('gsis_id').team)
    a[['sn','g','share','inj']]=a[['sn','g','share','inj']].fillna(0);a['pos']=a.index.map(_c);a=a[a.pos.notna()].copy();a['tg']=len(g)*2/32;a['team']=a.team.replace(FT)
    st=pd.read_csv(f'data/p{y}.csv').groupby('player_id').sum(numeric_only=True);ad=_adv['def'];ad=ad[ad.season==y].sort_values('g').drop_duplicates('pfr_id',keep='last').set_index('pfr_id')
    S=lambda c:pd.Series(a.index.map(st[c]) if c in st else 0,index=a.index).fillna(0).astype(float);A=lambda c:a.pfr.map(ad[c]).fillna(0).astype(float)
    a['vol']=a.sn;a['rate']=1.;R=pd.Series(0.,index=a.index)
    rec=S('receiving_yards')+9*S('receiving_first_downs')+20*S('receiving_tds');ru=S('rushing_yards')+9*S('rushing_first_downs')+20*S('rushing_tds');re,rr=S('receiving_epa'),S('rushing_epa')
    pr=A('prss')+S('def_sacks');tfl=S('def_tackles_for_loss');tk=S('def_tackles_solo')+.5*S('def_tackle_assists');cov=A('tgt')*7.4-A('yds')-20*A('td')+30*S('def_interceptions');pd_=S('def_pass_defended');mt=-A('m_tkl')
    F={'RB':[(1,rec+ru),(.5,re+rr)],'WR':[(1,rec),(.5,re)],'TE':[(1,rec),(.4,re)],'EDGE':[(1,pr),(.4,tfl)],'IDL':[(1,pr),(.5,tfl),(.2,tk)],'LB':[(.7,tk),(.6,cov),(.5,tfl),(.4,pr),(.3,mt)],'CB':[(1,cov),(.7,pd_),(.2,mt)],'S':[(.8,cov),(.6,pd_),(.4,tk),(.4,mt)]}
    for p,parts in F.items():
        m=a.pos==p;n=a.sn[m];z=sum(w*zrate(x[m],n,150) for w,x in parts);z/=np.sqrt(np.average(z**2,weights=n+1e-9));R[m]=z
    m=a.pos=='QB';pl_=S('attempts')+S('sacks_suffered')+S('carries');ep=S('passing_epa')+S('rushing_epa');a.loc[m,'vol']=pl_[m];R[m]=(ep[m]/pl_[m].clip(lower=1))
    ap=_adv['pass'];ap=ap[ap.season==y];ap=ap.assign(t=ap.team.replace(FT)).groupby('t')[['times_pressured','pass_attempts']].sum();ar=_adv['rush'];ar=ar[(ar.season==y)&(ar.pos!='QB')];ar=ar.assign(t=ar.tm.replace(FT)).groupby('t')[['ybc','att']].sum()
    nz=lambda s:(s-s.mean())/s.std();T=set(rw.team);q1=ap.times_pressured/ap.pass_attempts;q2=ar.ybc/ar.att;ol=(nz(q2[q2.index.isin(T)])-nz(q1[q1.index.isin(T)]))/2
    m=a.pos.isin(['OT','IOL']);R[m]=a.team[m].map(ol).fillna(0)
    a['z']=R;a['mult']=np.where(a.pos=='QB',R+.22,np.where(a.pos.isin(['OT','IOL']),1+LINE*R,(1+.45*R.clip(-2,2.5)).clip(lower=.05)))
    a['perf']=a.vol*a.mult*17/a.tg
    a['age']=(pd.Timestamp(f'{y+1}-09-01')-pd.to_datetime(a.index.map(_pl.birth_date))).days/365.25;a['pick']=pd.Series(a.index.map(_pl.draft_pick),index=a.index).fillna(300).astype(float);a['exp']=y-pd.Series(a.index.map(_pl.rookie_season),index=a.index).fillna(y-5)
    return a
P0=dict(w2=0.3,w3=0.15,kr=600,ka=17,krole=20,age=0.06,q=0.75,vp=0.15,risk=.35,st=0.0)  # tuned on 2020-2022 seasons, tested on 2023-2025
def project(y,P=P0):
    """expected 17-game production next season, using seasons y-2..y only.
    Recent seasons set the level; total games over three seasons decide how far it is trusted.
    A season with 6+ games lost to injury counts q as much, since roles and form there are not normal."""
    S=[season(k) for k in(y,y-1,y-2)];ids=S[0].index;o=S[0][['pos','team','age','pick','exp','sn','g','inj','tg','perf']].copy()
    X=[s.reindex(ids) for s in S];f=lambda x,c:x[c].fillna(0);W=[w*np.where(f(x,'inj')>=6,P['q'],1) for w,x in zip([1,P['w2'],P['w3']],X)]
    qb=o.pos=='QB';vw=sum(w*f(x,'vol') for w,x in zip(W,X));vn=sum(f(x,'vol') for x in X)
    m=sum(w*f(x,'vol')*x['mult'].fillna(0) for w,x in zip(W,X))/vw.clip(lower=1);k=np.where(qb,P['kr']/2,P['kr']);r=vn/(vn+k);o['rate']=r*m+(1-r)*np.where(qb,.10,.95)
    gw=sum(w*f(x,'g') for w,x in zip(W,X));gn=sum(f(x,'g') for x in X);sh=sum(w*f(x,'g')*x['share'].fillna(0) for w,x in zip(W,X))/gw.clip(lower=.1)
    best=np.max([np.where(f(x,'g')>=6,x['share'].fillna(0),0) for x in X],0)
    pr=np.where(o.exp<=2,P['vp']+.55*np.exp(-o.pick/60),P['vp']);pr=pr+P['st']*np.maximum(0,best-pr);r=gn/(gn+P['krole']);o['role']=r*sh+(1-r)*pr
    U=[1,.7,.5];mi=sum(w*f(x,'inj') for w,x in zip(U,X));tot=mi+sum(w*f(x,'g') for w,x in zip(U,X));o['avail']=.87-P['risk']*((mi+P['ka']*.13)/(tot+P['ka'])-.13)  # risk=.35 matches how weakly past injuries predict future ones; 0 = same risk for everyone
    ag=np.where(qb,1,np.clip(1-P['age']*(o.age.fillna(27)-27),.5,1.15));o['agef']=ag;o['c']=np.where(o.rate>0,(vn/(vn+k))*f(X[0],'vol')*W[0]/vw.clip(lower=1)/o.rate,0);o['mult']=X[0]['mult'].fillna(0);o['healthy']=o.rate*o.role*ag*np.where(qb,36,62)*17;o['proj']=o.rate*o.role*o.avail*ag*np.where(qb,36,62)*17;return o
def price(perf,pos,mk):
    r=perf.groupby(pos).rank(ascending=False,method='first').astype(int);return pd.Series([mk[p][min(i-1,len(mk[p])-1)] for i,p in zip(r,pos)],index=perf.index)
def evaluate(y,mk,P=P0):
    o=project(y,P);prev=season(y-1).reindex(o.index);n=season(y+1)
    keep=(o.sn>=200)|(prev.sn.fillna(0)>=300);o=o[keep].copy();o['next']=n.perf.reindex(o.index).fillna(0)
    o['pace']=o.perf*o.tg/(o.tg-o.inj).clip(lower=1);o['hurt']=(o.inj>=6);r=[];pw=price(prev.perf.reindex(o.index).fillna(0),o.pos,mk);pk=prev.perf.reindex(o.index).fillna(0).groupby(o.pos).rank(ascending=False);o['star']=o.hurt&(pk<=32)&(pk>0)
    act=price(o.next,o.pos,mk)
    for m in('perf','pace','proj'):
        e=(price(o[m],o.pos,mk)-act);rh=np.mean([o[o.pos==p][[m,'next']].corr('spearman').iloc[0,1] for p in o.pos.unique()]);h=o.hurt;st=o.star;r.append((y,m,int(st.sum()),act[st].mean(),price(o[m],o.pos,mk)[st].mean(),e[st].abs().mean(),len(o),rh,e.abs().mean(),int(h.sum()),e[h].abs().mean(),e[h].mean(),o[h][[m,'next']].rank().corr().iloc[0,1]))
    return pd.DataFrame(r,columns='yr method n_star star_actual star_pred mae_star n rho mae n_hurt mae_hurt bias_hurt rho_hurt'.split())
if __name__=='__main__':
    import json
    mk=json.load(open('out/data.json'))['market'];tr=(2020,2021,2022);te=(2023,2024,2025)
    ev=lambda P,ys:pd.concat([evaluate(y,mk,P) for y in ys]).groupby('method')[['rho','mae','rho_hurt','mae_hurt','n_star','star_actual','star_pred','mae_star']].mean()
    def obj(P):
        x=ev(P,tr).loc['proj'];return -(x.rho+.3*x.rho_hurt-.01*x.mae-.003*x.mae_star)
    P=dict(P0)
    for rnd in range(3):
        for key,vals in dict(st=(0,.25,.5,.75,1),q=(.15,.3,.5,.75,1),w2=(.3,.45,.6,.8),w3=(0,.15,.3,.5),kr=(100,300,600,1200),krole=(1,3,6,10,20),vp=(.05,.15,.25),age=(.015,.03,.045,.06,.08)).items():
            sc=[(obj({**P,key:v}),v) for v in vals];P[key]=min(sc)[1]
    print(P);print('TRAIN\n',ev(P,tr).round(3).to_string());print('TEST\n',ev(P,te).round(3).to_string())
    json.dump(P,open('out/params.json','w'))
