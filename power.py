"""Market power ratings: weighted least squares on sportsbook lines."""
import pandas as pd,numpy as np,json
from scipy.stats import norm
FIX={'OAK':'LV','SD':'LAC','STL':'LA','LAR':'LA'}
def load():
    g=pd.read_csv('data/games.csv',low_memory=False)
    for c in('home_team','away_team'): g[c]=g[c].replace(FIX)
    g=g[g.season>=2006].copy(); g['neutral']=(g.location=='Neutral').astype(int)
    imp=lambda m: np.where(m<0,-m/(-m+100),100/(m+100))
    h,a=imp(g.home_moneyline),imp(g.away_moneyline); g['p']=h/(h+a)
    g['margin']=g.home_score-g.away_score
    k=g.p.between(.03,.97)&g.spread_line.notna()
    x=norm.ppf(g.p[k]); s=(x*g.spread_line[k]).sum()/(x*x).sum()
    g['mlm']=np.where(k,norm.ppf(g.p.clip(.03,.97))*s,g.spread_line)
    return g,s
OFFWEEKS=None
def clock(s,w,gap): return (s-2006)*(22+gap)+w
def fit(d,now,hl,gap,teams,ridge=.05,ycol='y'):
    """returns rating (points vs average), hfa"""
    ix={t:i for i,t in enumerate(teams)};n=len(teams)
    age=np.maximum(0,now-d.t.values); w=.5**(age/hl)
    if 'wt' in d: w=w*d.wt.values
    X=np.zeros((len(d),n+1));r=np.arange(len(d))
    X[r,d.home_team.map(ix)]=1;X[r,d.away_team.map(ix)]=-1;X[:,n]=1-d.neutral.values
    A=(X*w[:,None]).T@X+np.eye(n+1)*ridge
    b=np.linalg.solve(A,(X*w[:,None]).T@d[ycol].values)
    return b[:n]-b[:n].mean(),b[n]
def backtest(g,seasons,hl,gap,mlw,resw,scores=False,minwk=2):
    teams=sorted(g.home_team.unique());ix={t:i for i,t in enumerate(teams)}
    g=g.copy();g['t']=clock(g.season,g.week,gap)
    g['y']=(1-mlw)*g.spread_line+mlw*g.mlm
    if resw: g['y']=g.y+resw*(g.margin-g.y)
    if scores: g['y']=g.margin
    g=g[g.y.notna()&g.margin.notna()];out=[]
    for s in seasons:
        for wk in range(minwk,g[g.season==s].week.max()+1):
            tst=g[(g.season==s)&(g.week==wk)]
            if not len(tst):continue
            now=clock(s,wk,gap)-1
            tr=g[(g.t<=now)&(g.t>now-60)]
            R,h=fit(tr,now,hl,gap,teams)
            p=R[tst.home_team.map(ix)]-R[tst.away_team.map(ix)]+h*(1-tst.neutral)
            out.append(pd.DataFrame(dict(season=s,wk=wk,p=p.values,line=tst.spread_line.values,m=tst.margin.values)))
    return pd.concat(out)
def score(o): return dict(n=len(o),mae=round(abs(o.p-o.m).mean(),3),rmse_line=round(((o.p-o.line)**2).mean()**.5,3),line_mae=round(abs(o.line-o.m).mean(),3),
    win=round(((o.p>0)==(o.m>0))[o.m!=0].mean(),4),line_win=round(((o.line>0)==(o.m>0))[(o.m!=0)&(o.line!=0)].mean(),4))
PAST=.2   # a played game's line counts this much next to an upcoming one, before fading further
def lines_at(g,now):
    """What the rankings use at one moment: lines for this week and next, plus older lines as a faint anchor. No scores."""
    d=g[g.y.notna()&(g.t<=now+1)&(g.t>now-60)].copy();d['wt']=np.where(d.t>=now,1.,PAST);return d
def backtest_live(g,seasons,gap=8,hl=3,scores=False):
    """Predict games two weeks ahead, the first ones whose own line the rating has not seen."""
    teams=sorted(g.home_team.unique());ix={t:i for i,t in enumerate(teams)};g=g.copy();g['t']=clock(g.season,g.week,gap);g['y']=.5*g.spread_line+.5*g.mlm;out=[]
    for s in seasons:
        for w in range(3,17):
            q=g[(g.season==s)&(g.week==w+2)&g.margin.notna()&g.y.notna()]
            if not len(q):continue
            now=clock(s,w,gap);d=lines_at(g,now)
            if scores:d=g[(g.t<now)&(g.t>now-60)&g.margin.notna()].assign(y=lambda x:x.margin)
            R,h=fit(d,now,12 if scores else hl,gap,teams);p=R[q.home_team.map(ix)]-R[q.away_team.map(ix)]+h*(1-q.neutral)
            out.append(pd.DataFrame(dict(p=p.values,line=q.spread_line.values,m=q.margin.values)))
    return pd.concat(out)
if __name__=='__main__':
    g,s=load();print('sigma',s)
    tr=range(2010,2020);best=None
    for hl in(3,5,7,10):
        for gap in(4,12):
            r=score(backtest(g,tr,hl,gap,.5,0));print(hl,gap,r['mae'],r['rmse_line'],r['win'])
    for mlw in(0,1):print('mlw',mlw,score(backtest(g,tr,5,4,mlw,0)))
    for rw in(.05,.1,.15,.25,.4):print('resw',rw,score(backtest(g,tr,5,4,.5,rw)))
    print('scores only',[ (h,score(backtest(g,tr,h,4,.5,0,scores=True))) for h in(7,12)])
