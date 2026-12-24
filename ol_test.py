# How much does the market credit a lineman for his team's line? New contracts vs prior-season snaps and line score.
from project import *
c=pd.read_parquet('data/contracts.parquet',columns=['gsis_id','year_signed','apy_cap_pct','years','draft_year']).dropna(subset=['gsis_id'])
R=[]
for y in range(2018,2026):
    s=season(y);s=s[s.pos.isin(['OT','IOL'])&(s.sn>=200)];k=c[(c.year_signed==y+1)&((c.year_signed-c.draft_year.fillna(0))>=3)].sort_values('apy_cap_pct').drop_duplicates('gsis_id',keep='last').set_index('gsis_id').apy_cap_pct
    d=s.join(k,how='inner');d['share']=d.sn/d.sn.max();R.append(d)
R=pd.concat(R);R=R[R.apy_cap_pct>0];y=np.log(R.apy_cap_pct);print(len(R))
X=np.c_[np.ones(len(R)),np.log(R.share),R.z,(R.pos=='OT')*1.,R.age-27];b,res,_,_=np.linalg.lstsq(X,y,rcond=None);se=np.sqrt(res[0]/(len(R)-5)*np.diag(np.linalg.inv(X.T@X)))
print(dict(zip(['c','log_snaps','line','OT','age'],zip(b.round(3),se.round(3)))));print('line score worth, in snap terms: c =',round(b[2]/b[1],3),'+/-',round(se[2]/b[1],3))
