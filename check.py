"""Stop a bad update from replacing the live site."""
import json,math
D=json.load(open('site/data.json'));T=D['teams'];P=D['players']
assert len(T)==32,'expected 32 teams';assert len(P)>1500,f'only {len(P)} players';assert len(D['picks'])>2000,'draft picks missing'
for t in T:
    for k in('r','cap','xw','track','dc'):assert isinstance(t[k],(int,float)) and math.isfinite(t[k]),(t['t'],k)
    assert abs(t['r'])<25,(t['t'],t['r'])
assert abs(sum(t['r'] for t in T))<1 and 95<sum(t['sb'] for t in T)<105
print('Checks passed. Week',D['week'],'as of',D['asof'])
