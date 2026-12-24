import pandas as pd,numpy as np,json,datetime as dt,warnings
warnings.filterwarnings('ignore')
from power import *
from manual_inputs import *
from scipy.optimize import curve_fit
HL,GAP,RW=3,8,.2; SEASON=2026
rng=np.random.default_rng(7)
g,sig=load(); teams=sorted(g.home_team.unique()); ix={t:i for i,t in enumerate(teams)}
tc=pd.read_csv('data/tc.csv').set_index('team_abbr')
g['t']=clock(g.season,g.week,GAP); base=.5*g.spread_line+.5*g.mlm; g['y']=base+RW*(g.margin.fillna(base)-base)
cur=g[g.season==SEASON]; played=int(cur[cur.margin.notna()].week.max()); now=clock(SEASON,played+1,GAP)
def rate(now,ycol='y',src=None):
    d=(g if src is None else src);d=d[d[ycol].notna()&(d.t<=now+1)&(d.t>now-60)];d=d[(d.margin.notna())|(d.t>=now)]
    return fit(d,now,HL,GAP,teams,ycol=ycol)
R,H=rate(now)
# offence / defence split from totals
def split(now):
    d=g[g.total_line.notna()&g.y.notna()&(g.t<=now+1)&(g.t>now-60)];n=len(teams);X=np.zeros((2*len(d),2*n+2));r=np.arange(len(d));h=d.home_team.map(ix).values;a=d.away_team.map(ix).values
    m=d.y.values;tot=d.total_line+RW*((d.home_score+d.away_score).fillna(d.total_line)-d.total_line)
    X[r,h]=1;X[r,n+a]=-1;X[r,2*n]=1;X[r,2*n+1]=.5*(1-d.neutral);k=len(d);X[k+r,a]=1;X[k+r,n+h]=-1;X[k+r,2*n]=1;X[k+r,2*n+1]=-.5*(1-d.neutral)
    y=np.r_[(tot+m)/2,(tot-m)/2];w=np.tile(.5**(np.maximum(0,now-d.t.values)/HL),2);P=np.eye(2*n+2)*.05;P[2*n,2*n]=0
    b=np.linalg.solve((X*w[:,None]).T@X+P,(X*w[:,None]).T@y);return b[:n]-b[:n].mean(),b[n:2*n]-b[n:2*n].mean()
O,D=split(now)
trend={t:[] for t in teams}
for wk in range(1,played+1):
    d=g[(g.t<=clock(SEASON,wk,GAP))];r,_=fit(d[d.y.notna()&(d.t>clock(SEASON,wk,GAP)-60)],clock(SEASON,wk,GAP),HL,GAP,teams)
    for t in teams:trend[t].append(round(r[ix[t]],1))
for t in teams:trend[t].append(round(R[ix[t]],1))
test=score(backtest(g.drop(columns=['t','y']),range(2020,2027),HL,GAP,.5,RW)); base_s=score(backtest(g.drop(columns=['t','y']),range(2020,2027),12,4,.5,0,scores=True)); base_l=score(backtest(g.drop(columns=['t','y']),range(2020,2027),HL,GAP,.5,0))
print('HELD OUT',test,'\nscores',base_s,'\nlines only',base_l,'hfa',H)
# ---- season simulation
N=20000; conf=np.array([tc.team_conf[t]=='AFC' for t in teams]);divs=[tc.team_division[t] for t in teams];dv=np.array([sorted(set(divs)).index(x) for x in divs])
W=np.zeros((N,32));CW=np.zeros((N,32));DW=np.zeros((N,32));Gm=np.zeros(32);CG=np.zeros(32);DG=np.zeros(32)
opp=[[] for _ in teams];strength=R+rng.normal(0,2.5,(N,32))
sg=cur[cur.game_type=='REG']
for _,x in sg.iterrows():
    h,a=ix[x.home_team],ix[x.away_team];Gm[h]+=1;Gm[a]+=1;opp[h].append(a);opp[a].append(h)
    if pd.notna(x.margin): hw=np.full(N,1. if x.margin>0 else 0. if x.margin<0 else .5)
    else:
        mu=strength[:,h]-strength[:,a]+H*(1-x.neutral)
        if pd.notna(x.spread_line): mu=mu*.3+.7*x.spread_line
        hw=(rng.normal(mu,12.5)>0).astype(float)
    W[:,h]+=hw;W[:,a]+=1-hw
    if conf[h]==conf[a]:CW[:,h]+=hw;CW[:,a]+=1-hw;CG[h]+=1;CG[a]+=1
    if dv[h]==dv[a]:DW[:,h]+=hw;DW[:,a]+=1-hw;DG[h]+=1;DG[a]+=1
pct=W/Gm;sos=np.stack([pct[:,o].mean(1) for o in opp],1);noise=rng.random((N,32))*1e-6
seedkey=pct*1e3+CW/CG*1+sos*.01+noise; divkey=pct*1e3+DW/DG*1+CW/CG*.05+noise
win_div=np.zeros((N,32),bool);rows=np.arange(N)
for k in range(8):
    m=np.where(dv==k)[0];win_div[rows,m[divkey[:,m].argmax(1)]]=True
# once the playoffs start, use the real bracket and real winners
post=cur[(cur.game_type!='REG')&cur.home_team.notna()&cur.away_team.notna()];real={(ix[x.home_team],ix[x.away_team]):x.margin for x in post.itertuples() if pd.notna(x.margin) and x.margin!=0}
real.update({(a,h):-m for (h,a),m in list(real.items())});wc=post[post.game_type=='WC'];po=np.zeros((N,32),bool);stage=np.zeros((N,32),int);champs=[]
for c in(True,False):
    m=np.where(conf==c)[0];key=seedkey[:,m]+win_div[:,m]*1e6;order=m[np.argsort(-key,1)][:,:7]
    g7=[(ix[x.home_team],ix[x.away_team]) for x in wc.itertuples() if conf[ix[x.home_team]]==c]
    if len(g7)==3:
        g7.sort(key=lambda z:-(pct[0,z[0]]*1e3+pct[0,z[1]]*-1));inwc={t for z in g7 for t in z};bye=[t for t in m if t not in inwc and win_div[0,t]];bye=max(bye or [t for t in m if t not in inwc],key=lambda t:pct[0,t])
        hs=[z[0] for z in g7];aw=sorted([z[1] for z in g7],key=lambda t:pct[0,t]);fixed=[bye]+hs+[0]*3
        for q,(h,a) in enumerate(g7):fixed[6-q]=a
        order=np.tile(np.array(fixed),(N,1))
    for j in range(7):po[rows,order[:,j]]=True;stage[rows,order[:,j]]=1
    seed=np.full((N,32),99);[seed.__setitem__((rows,order[:,j]),j) for j in range(7)]
    def play(h,a,neutral=0):
        w=rng.normal(strength[rows,h]-strength[rows,a]+H*(1-neutral),12.5)>0
        for (x,y),mg in real.items():w=np.where((h==x)&(a==y),mg>0,w)
        return np.where(w,h,a)
    s1=order[:,0];alive=np.stack([s1]+[play(order[:,i],order[:,7-i]) for i in(1,2,3)],1)
    stage[rows,s1]=2
    for j in range(1,4):stage[rows,alive[:,j]]=2
    srt=np.argsort(seed[rows[:,None],alive],1);al=np.take_along_axis(alive,srt,1)
    w1=play(al[:,0],al[:,3]);w2=play(al[:,1],al[:,2]);stage[rows,w1]=3;stage[rows,w2]=3
    hi=np.where(seed[rows,w1]<seed[rows,w2],w1,w2);lo=np.where(hi==w1,w2,w1);cc=play(hi,lo);stage[rows,cc]=4;champs.append(cc)
sb=play(champs[0],champs[1],1);stage[rows,sb]=5
dkey=stage*1e4+pct*1e3+sos*1e1+noise*10;slot=np.argsort(np.argsort(dkey,1),1)+1
v=pd.read_csv('data/draft_values.csv').set_index('pick').otc;V=np.r_[0,v.values];top=V[1]
capv={t:0. for t in teams};picks={t:[] for t in teams};tr={(r,o):w for r,o,w in TRADED}
def add(own,r,orig,sl):
    p=(r-1)*32+sl;val=V[p].mean();capv[own]+=val;picks[own].append(dict(r=r,o=orig,p=round(float(sl.mean()),1),v=round(val/top*100,1)))
a,b,best,rest=BEST_OF
for r in range(1,6):
    for t in teams:
        if r==1 and t in(a,b):continue
        add(tr.get((r,t),t),r,t,slot[:,ix[t]])
add(best,1,f'{a}/{b} (better)',np.minimum(slot[:,ix[a]],slot[:,ix[b]]));add(rest,1,f'{a}/{b} (other)',np.maximum(slot[:,ix[a]],slot[:,ix[b]]))
# ---- contracts vs performance
ro=pd.read_csv('data/roster26.csv',low_memory=False);ro=ro[ro.status.isin(['ACT','RES','INA','EXE'])&~ro.gsis_id.isin(RETIRED)]
sn=pd.read_csv('data/snaps26.csv');sn=sn.groupby('pfr_player_id')[['offense_snaps','defense_snaps']].sum()
pl=pd.read_csv('data/players.csv',low_memory=False)[['gsis_id','pfr_id','pff_id']].dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id')
ro['pfr_id']=ro.pfr_id.fillna(ro.gsis_id.map(pl.pfr_id));ro['pff_id']=ro.pff_id.fillna(ro.gsis_id.map(pl.pff_id))
k=pd.read_parquet('data/contracts.parquet',columns=['player','position','is_active','year_signed','years','apy','gsis_id','otc_id','season_history']);allk=k;k=k[k.is_active].sort_values(['year_signed','apy']).drop_duplicates('otc_id',keep='last')
nick={tc.team_nick[t]:t for t in teams}
def cell(sh,yr,f):
    if sh is None:return None
    z=[y[f] for y in sh if y['year']==str(yr)];return z[-1] if z else None
k['cap26']=k.season_history.map(lambda s:cell(s,2026,'cap_number'));k['base27']=k.season_history.map(lambda s:cell(s,2027,'base_salary'));
kk=k.drop_duplicates('gsis_id',keep='last').set_index('gsis_id')
G={'QB':'QB','RB':'RB','FB':None,'WR':'WR','TE':'TE','LT':'OT','RT':'OT','LG':'IOL','RG':'IOL','C':'IOL','ED':'EDGE','IDL':'IDL','LB':'LB','CB':'CB','S':'S'}
P=ro[ro.gsis_id.isin(kk.index)].copy();print('roster',len(ro),'with contract',len(P))
P['pos']=P.gsis_id.map(kk.position).map(G);P['pos']=P.gsis_id.map({'00-0040718':'CB'}).fillna(P.pos);P=P[P.pos.notna()]
for c in('apy','years','year_signed','cap26','base27'):P[c]=P.gsis_id.map(kk[c])
P['osn']=P.pfr_id.map(sn.offense_snaps).fillna(0);P['dsn']=P.pfr_id.map(sn.defense_snaps).fillna(0)
st=pd.read_csv('data/player26.csv').groupby('player_id').sum(numeric_only=True)
ad=pd.read_csv('data/adv_def.csv');ad=ad[ad.season==SEASON].sort_values('g').drop_duplicates('pfr_id',keep='last').set_index('pfr_id')
S=lambda c:P.gsis_id.map(st[c]).fillna(0);A=lambda c:P.pfr_id.map(ad[c]).fillna(0)
DEF=P.pos.isin(['EDGE','IDL','LB','CB','S']);P['sn']=np.where(DEF,P.dsn,P.osn)
def eff(num,den,prior,m):
    """shrunken rate, z-scored inside a position"""
    r=(num[m]+prior*(num[m].sum()/den[m].sum()))/(den[m]+prior);w=den[m];mu=np.average(r,weights=w+1e-9);sd=np.sqrt(np.average((r-mu)**2,weights=w+1e-9));return (r-mu)/sd
P['perf']=0.
m=P.pos=='QB';pl_=S('attempts')+S('sacks_suffered')+S('carries');P.loc[m,'perf']=((S('passing_epa')+S('rushing_epa'))+.22*pl_)[m];P.loc[m,'eff']=eff(S('passing_epa')+S('rushing_epa'),pl_,80,m)
one=P.sn
def comb(pos,parts):
    m=P.pos==pos;z=sum(w*eff(n,one,150,m) for w,n in parts);z=z/z.std();P.loc[m,'eff']=z;P.loc[m,'perf']=P.sn[m]*(1+.45*z.clip(-2,2.5)).clip(lower=.05)
recv=S('receiving_yards')+9*S('receiving_first_downs')+20*S('receiving_tds');rush=S('rushing_yards')+9*S('rushing_first_downs')+20*S('rushing_tds')
comb('RB',[(1,recv+rush),(.5,S('rushing_epa')+S('receiving_epa'))]);comb('WR',[(1,recv),(.5,S('receiving_epa'))]);comb('TE',[(1,recv),(.4,S('receiving_epa'))])
pr=A('prss');sk=S('def_sacks');tfl=S('def_tackles_for_loss');tk=S('def_tackles_solo')+.5*S('def_tackle_assists');cov=A('tgt')*7.4-A('yds')-20*A('td')+30*S('def_interceptions');pd_=S('def_pass_defended');mt=-A('m_tkl')
comb('EDGE',[(1,pr+sk),(.4,tfl)]);comb('IDL',[(1,pr+sk),(.5,tfl),(.2,tk)]);comb('LB',[(.7,tk),(.6,cov),(.5,tfl),(.4,pr),(.3,mt)]);comb('CB',[(1,cov),(.7,pd_),(.2,mt)]);comb('S',[(.8,cov),(.6,pd_),(.4,tk),(.4,mt)])
# offensive line: only team-level line play is public
ap=pd.read_csv('data/adv_pass.csv');ap=ap[ap.season==SEASON].copy();ap['team']=ap.team.replace(dict(LAR='LA',GNB='GB',KAN='KC',LVR='LV',NOR='NO',NWE='NE',SFO='SF',TAM='TB'));ap=ap[ap.team.isin(teams)]
pp=ap.groupby('team').apply(lambda d:d.times_pressured.sum()/d.pass_attempts.sum());ar=pd.read_csv('data/adv_rush.csv');ar=ar[(ar.season==SEASON)&(ar.pos!='QB')].copy();ar['tm']=ar.tm.replace(dict(LAR='LA',GNB='GB',KAN='KC',LVR='LV',NOR='NO',NWE='NE',SFO='SF',TAM='TB'));rb=ar[ar.tm.isin(teams)].groupby('tm').apply(lambda d:d.ybc.sum()/d.att.sum())
z=lambda s:(s-s.mean())/s.std();ol=(-z(pp)+z(rb))/2;print('OL teams',len(ol.dropna()))
m=P.pos.isin(['OT','IOL']);P.loc[m,'eff']=P.team[m].map(ol);P.loc[m,'perf']=P.sn[m]*(1+.2*P.eff[m])
P['val']=0.;mk={}
for pos in P.pos.unique():
    c=k[(k.position.map(G)==pos)];vet=c[~((c.years==4)&(c.year_signed>=2023)&(c.apy<14)&c.player.isin(allk[(allk.year_signed>=2023)].player)&c.gsis_id.isin(ro[ro.entry_year>=2023].gsis_id))].apy.sort_values(ascending=False).values
    mk[pos]=[round(float(x),2) for x in vet[:130]]
    m=(P.pos==pos);q=P[m].perf.rank(ascending=False,method='first').astype(int).values-1
    val=np.array([vet[min(i,len(vet)-1)] for i in q]);P.loc[m,'val']=np.where(P.sn[m]<100,np.minimum(val,1.0),val)
    P.loc[m,'rk']=q+1
# linemen: price with and without credit for the team's line, use the midpoint, keep both as a range
OL=P.pos.isin(['OT','IOL'])
for c in('t1','l1','h1','t2','l2','h2'):P[c]='' if c[0]=='t' else 0.
def rng_(pos,a,b,cap):
    L=mk[pos];ra=a.rank(ascending=False,method='first').astype(int);rb=b.rank(ascending=False,method='first').astype(int)
    pa=np.array([L[min(i-1,len(L)-1)] for i in ra]);pb=np.array([L[min(i-1,len(L)-1)] for i in rb]);pa=np.where(cap,np.minimum(pa,1.),pa);pb=np.where(cap,np.minimum(pb,1.),pb)
    tier=[f'{min(x,y)}–{max(x,y)}' if x!=y else str(x) for x,y in zip(ra,rb)];return tier,np.minimum(pa,pb),np.maximum(pa,pb)
for pos in('OT','IOL'):
    m=P.pos==pos;t_,lo_,hi_=rng_(pos,P[m].perf,P[m].sn,P[m].sn<100);P.loc[m,'t1']=t_;P.loc[m,'l1']=lo_;P.loc[m,'h1']=hi_;P.loc[m,'val']=(lo_+hi_)/2;P.loc[m,'rk']=P[m].val.rank(ascending=False,method='first')
P['sur']=P.val-P.apy
# ---- expected going forward, and injuries
import project as pj
E_=pj.project(SEASON);P=P.drop_duplicates('gsis_id').set_index('gsis_id',drop=False)
for c in('proj','c','mult','healthy','inj'):P[c]=E_[c].reindex(P.index).fillna(0)
P['ew']=0.;P['erk']=0;P['lost']=0.
for pos in P.pos.unique():
    m=P.pos==pos;q=P[m].proj.rank(ascending=False,method='first').astype(int)-1;L=mk[pos];P.loc[m,'ew']=[L[min(i,len(L)-1)] for i in q];P.loc[m,'erk']=q+1
    ss=np.sort(P[m].proj.values)[::-1];P.loc[m,'lost']=[L[min(int((ss>h).sum()),len(L)-1)]*n/played_g if n else 0. for h,n,played_g in zip(P[m].healthy,P[m].inj,[E_.tg.iloc[0]]*int(m.sum()))]
pj.LINE=0;pj.season.cache_clear();P['proj0']=pj.project(SEASON).proj.reindex(P.index).fillna(0);pj.LINE=.2;pj.season.cache_clear()
for pos in('OT','IOL'):
    m=P.pos==pos;t_,lo_,hi_=rng_(pos,P[m].proj,P[m].proj0,np.zeros(m.sum(),bool));P.loc[m,'t2']=t_;P.loc[m,'l2']=lo_;P.loc[m,'h2']=hi_;P.loc[m,'ew']=(lo_+hi_)/2;P.loc[m,'erk']=P[m].ew.rank(ascending=False,method='first').astype(int)
rw=pd.read_csv(f'data/rw{SEASON}.csv',low_memory=False);rw=rw.sort_values('week').drop_duplicates('gsis_id',keep='last').set_index('gsis_id')
# ---- seasons of team control after this one (2027-2029), and what each costs
HZ=[SEASON+1,SEASON+2,SEASON+3]
cash=lambda sh:{int(y['year']):(y['cash_paid'] or 0) for y in (sh if sh is not None else []) if y['year'] and str(y['year']).isdigit()}
kc=kk[~kk.index.duplicated(keep='last')];ent=ro.drop_duplicates('gsis_id').set_index('gsis_id').entry_year;pk=pd.read_csv('data/players.csv',low_memory=False).dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id')[['draft_year','draft_round']]
acc={}                       # accrued seasons: 6+ weeks on the roster or injured list
for y in range(SEASON-4,SEASON+1):
    a=pd.read_csv(f'data/rw{y}.csv',low_memory=False,usecols=['gsis_id','status','week','game_type']);a=a[(a.game_type=='REG')&a.status.isin(['ACT','INA','RES'])].groupby('gsis_id').week.nunique()
    for i in a[a>=6].index:acc[i]=acc.get(i,0)+1
def rook1(i):return i in pk.index and pk.draft_round[i]==1 and pk.draft_year[i]>=SEASON-3 and kc.year_signed[i]==pk.draft_year[i]
opt=pd.Series({i:cash(kc.season_history[i]).get(SEASON+1,0) for i in P.index if rook1(i) and pk.draft_year[i]==SEASON-3});OPT=opt[opt>5].groupby(P.pos).median();print('option prices',OPT.round(1).to_dict())
def control(i):
    c=cash(kc.season_history[i]);apy=kc.apy[i];pays=[];n=0;o=0
    for y in HZ:
        if c.get(y,0)<=.3:break
        pays.append(c[y] if rook1(i) and y==pk.draft_year[i]+4 else apy);n+=1
    if rook1(i) and pk.draft_year[i]>SEASON-3 and n<3 and SEASON+n==pk.draft_year[i]+3:pays.append(float(OPT.get(P.pos[i],OPT.median())));o=1   # option not decided yet
    elif n==0 and ent.get(i,2000)>=SEASON-4:
        a=acc.get(i,0)
        if a<=3:pays.append(1.2 if a<=2 else 5.5);o=2   # exclusive-rights / restricted free agent
    return [n,o,[round(float(x),2) for x in pays]]
def cutcost(i):
    """2027 cap hit, bonus money already paid but not yet charged, guarantees in 2027 and later, 2027 share of that bonus ($M)"""
    h={int(y['year']):y for y in (kc.season_history[i] if kc.season_history[i] is not None else []) if y['year'] and str(y['year']).isdigit()};f=lambda y,c:float(h.get(y,{}).get(c) or 0);ys=[y for y in h if y>SEASON]
    u=max(0,sum(f(y,'cap_number')-f(y,'cash_paid') for y in ys));n=SEASON+1
    return [round(x,3) for x in (f(n,'cap_number'),u,f(n,'guaranteed_salary'),sum(f(y,'guaranteed_salary') for y in ys if y>n),min(u,f(n,'prorated_bonus')))]
P['ctl']=[control(i)+[cutcost(i)] for i in P.index];print(P.ctl.map(lambda x:(x[0],x[1])).value_counts())
P['ir']=[(rw.status.get(i)=='RES') and (rw.status_description_abbr.get(i) in pj.INJ) for i in P.index]
ij=pd.read_csv(f'data/inj{SEASON}.csv');ij=ij[ij.report_primary_injury.notna()&(ij.report_status.isin(['Out','Doubtful']))].sort_values('week').drop_duplicates('gsis_id',keep='last').set_index('gsis_id').report_primary_injury
P['part']=[str(ij.get(i,'')).split(',')[0] for i in P.index]
P=P.reset_index(drop=True)
P['fa']=P.base27.isna()|(P.base27==0)
tm=P.groupby('team').agg(paid=('apy','sum'),val=('val','sum'),sur=('sur','sum'))
# ---- draft
d=pd.read_csv('data/draft_picks.csv');M={'GNB':'GB','KAN':'KC','LAR':'LA','LVR':'LV','NOR':'NO','NWE':'NE','OAK':'LV','SDG':'LAC','SFO':'SF','STL':'LA','TAM':'TB'};d['team']=d.team.replace(M);d['av']=d.w_av.fillna(0)
f=lambda p,a,b,c:a*np.exp(-b*p**.5)+c
e=d[d.season.between(2006,2025)].copy();cm=e.groupby('season').av.transform('mean');e['n']=e.av/cm;Q,_=curve_fit(f,e.pick,e.n,p0=[5,.3,.1]);e['x']=f(e.pick,*Q)*cm
# rescale expectation so each class sums to zero
e['x']*=e.groupby('season').av.transform('sum')/e.groupby('season').x.transform('sum')
hist=e.assign(r=(e.av-e.x)/e.groupby('season').av.transform('mean'))
ts=hist.groupby(['team','season']).apply(lambda q:(q.av-q.x).sum()/q.x.sum()).unstack();yy=np.mean([np.corrcoef(ts[y],ts[y+1])[0,1] for y in range(2006,2023)])
sn_=[]
for y in range(2019,2027):
    q=pd.read_csv(f'data/snaps{str(y) if y<2026 else "26"}.csv');q=q[(q.game_type=='REG')&(q.week<=played)];q['s']=q.offense_snaps+q.defense_snaps;s_=q.groupby('pfr_player_id').s.sum();r_=d[d.season==y].copy();r_['s']=r_.pfr_player_id.map(s_).fillna(0);sn_.append(r_)
sn_=pd.concat(sn_);tr_=sn_[sn_.season<2026];Q2,_=curve_fit(f,tr_.pick,tr_.s,p0=[1000,.2,10],maxfev=20000);c26=sn_[sn_.season==2026].copy();c26['av']=c26.s;c26['x']=f(c26.pick,*Q2).clip(lower=10);c26['x']*=c26.av.sum()/c26.x.sum()
rec=hist[hist.season.between(2016,2025)]
# recent classes have little data: weight class by information (AV accrued)
dr={}
for t in teams:
    q=rec[rec.team==t];w=1/ q.season.map(e.groupby('season').av.mean());act=q.av*w;ex=q.x*w;cw=np.minimum(1,(2026-q.season)/4.);pt=(cw*(act-ex)).sum()/(cw*ex).sum()
    i=rng.integers(0,len(q),(2000,len(q)));n_=(cw*(act-ex)).values[i].sum(1);de=(cw*ex).values[i].sum(1);b_=n_/de
    dr[t]=dict(s=round(100*pt,1),lo=round(100*np.quantile(b_,.1),1),hi=round(100*np.quantile(b_,.9),1),hit=round(100*float((q.av>q.x).mean())),n=len(q),se=float(b_.std()))
var=np.var([x['s']/100 for x in dr.values()]);mse=np.mean([x['se']**2 for x in dr.values()]);print('draft signal var share',max(0,1-mse/var),'yoy',yy)
# ---- track record
pr3={};wl={}
for y in range(2023,2027):
    q=g[(g.season==y)&g.margin.notna()&(g.game_type=='REG')];r,_=fit(q,1e9,1e12,GAP,teams,ycol='margin')
    for t in teams:
        h=q[q.home_team==t].margin;aw=-q[q.away_team==t].margin;a_=pd.concat([h,aw]);pr3.setdefault(t,[]).append(round(r[ix[t]],1));wl.setdefault(t,[]).append([int((a_>0).sum()),int((a_<0).sum()),int((a_==0).sum()),int(a_.sum())])
P['short']=P.full_name
out=[]
for t in teams:
    i=ix[t];q=P[P.team==t];fa=q[q.fa].sort_values('ew',ascending=False)
    pc=np.array([v_ for v_ in pr3[t]]);tr3=float(np.dot(pc[:3],[.2,.3,.5]))
    out.append(dict(t=t,name=tc.team_name[t],nick=tc.team_nick[t],conf=tc.team_conf[t],div=tc.team_division[t],c=tc.team_color[t],c2=tc.team_color2[t],
     r=round(R[i],2),o=round(O[i],1),d=round(D[i],1),trend=trend[t],rec=wl[t][-1],wl=wl[t],pr=pr3[t],track=round(tr3,2),xw=round(W[:,i].mean(),1),po=round(100*po[:,i].mean(),1),dw=round(100*win_div[:,i].mean(),1),sb=round(100*(sb==i).mean(),1),
     cap=round(CAP[t][0]/1e6,1),rest=round(CAP[t][1]/1e6,1),paid=round(tm.paid[t],1),val=round(tm.val[t],1),sur=round(tm.sur[t],1),
     dc=round(capv[t]/top*100),picks=sorted(picks[t],key=lambda x:(x['r'],x['p'])),slot=round(slot[:,i].mean(),1),dr=dr[t],
     fa=[[x.full_name,x.pos,round(x.ew,1),round(x.apy,1)] for x in fa.head(5).itertuples()],faval=round(fa.val.sum(),1)))
print(P.groupby('pos').agg(n=('apy','size'),apy=('apy','sum'),val=('val','sum')))
# scheduled games
gm=[]
for _,x in cur[cur.margin.isna()].iterrows():
    mu=R[ix[x.home_team]]-R[ix[x.away_team]]+H*(1-x.neutral);gm.append([int(x.week),x.gameday,x.away_team,x.home_team,round(mu,1),None if pd.isna(x.spread_line) else x.spread_line])
P['pff_id']=P.pff_id.fillna(0).astype(int)
players=[[x.full_name,x.team,x.pos,int(x.sn),round(x.apy,2),round(x.val,2),int(x.rk),round(float(x.eff),2),int(x.pff_id),round(x.ew,2),int(x.erk),int(x.inj),int(x.ir),x.part if x.inj>0 else '',round(x.lost,1),round(x.proj,1),round(x.c,3),round(x.mult,3),x.ctl]+([x.t1,round(x.l1,1),round(x.h1,1),x.t2,round(x.l2,1),round(x.h2,1)] if x.pos in('OT','IOL') else []) for x in P.itertuples()]
al=pd.concat([rec[['season','round','pick','team','pfr_player_name','position','av','x']],c26[['season','round','pick','team','pfr_player_name','position','av','x']]])
dp=[[int(x.season),int(x.round),int(x.pick),x.team,x.pfr_player_name,x.position,int(x.av),round(x.x,1)] for x in al.sort_values(['season','pick']).itertuples()]
json.dump(dict(asof=str(dt.date.today()),week=played,hfa=round(H,2),test=test,scores=base_s,yoy=round(yy,2),teams=out,games=gm,players=players,market=mk,picks=dp,capsrc=CAP_SOURCE,capdate=CAP_DATE),open('out/data.json','w'),separators=(',',':'),default=float)
T=pd.DataFrame(out);print(T.sort_values('r',ascending=False)[['t','r','o','d','xw','po','sb','cap','paid','val','sur','dc','slot','track']].to_string());print(T.assign(s=T.dr.map(lambda x:x['s']),lo=T.dr.map(lambda x:x['lo']),hi=T.dr.map(lambda x:x['hi']),hit=T.dr.map(lambda x:x['hit'])).sort_values('s')[['t','s','lo','hi','hit']].to_string())
for p in P.pos.unique():print(p,P[P.pos==p].nlargest(6,'perf')[['full_name','sn','apy','val']].values.tolist(),mk[p][:5])
print(P.nsmallest(12,'sur')[['full_name','team','pos','sn','apy','val']]);print(P.nlargest(8,'sur')[['full_name','team','pos','sn','apy','val']])
