"""Hand-maintained inputs that have no free feed. Update each refresh."""
CAP_SOURCE='Over the Cap, effective 2027 cap space, read 23 Dec 2026'
CAP={'ATL':(109738919,40005753),'ARI':(80271883,36735870),'WAS':(75685591,58443356),'IND':(75679819,68308811),'MIA':(73854084,50711619),'LAC':(69678554,66227635),'NYJ':(67777559,76496894),'DET':(64582246,85880785),'LA':(63364458,65729719),'LV':(58042895,101851638),'CLE':(52901337,14331639),'TEN':(42372171,64624344),'CIN':(33907565,74588435),'SEA':(27534606,87249330),'NE':(27190649,54666882),'DEN':(18291637,109268704),'PHI':(17924583,-1264764),'MIN':(17364159,77473979),'NO':(16052957,71388146),'SF':(11536948,82398736),'NYG':(8909050,60471057),'DAL':(-2598437,114115389),'CAR':(-8343558,81280199),'GB':(-9076666,53612859),'TB':(-13018262,129654232),'PIT':(-15971278,101109505),'JAX':(-20139355,94799603),'KC':(-26837769,102793041),'CHI':(-31411725,40257850),'BUF':(-51855374,122453541),'BAL':(-56960327,106486225),'HOU':(-66357943,135610599)}
# 2027 picks that changed hands, rounds 1-5: (round, original team, owner). Source: Wikipedia 2027 NFL draft, cross-checked with ESPN for round 1
TRADED=[(1,'IND','NYJ'),(1,'LA','CLE'),(1,'CHI','TEN'),(1,'JAX','PHI'),
(2,'HOU','ARI'),(2,'JAX','ATL'),(2,'BUF','TEN'),
(3,'LA','KC'),(3,'PHI','MIN'),(3,'DAL','PIT'),(3,'SEA','IND'),(3,'MIN','LV'),
(4,'CHI','TEN'),(4,'DAL','GB'),(4,'NYG','CLE'),(4,'SEA','CLE'),(4,'PIT','DAL'),(4,'MIN','CAR'),(4,'SF','IND'),(4,'BAL','ARI'),(4,'KC','IND'),
(5,'CHI','NE'),(5,'NE','PHI'),(5,'NYG','MIN'),(5,'BAL','PHI'),(5,'ATL','CHI'),(5,'PIT','MIA'),(5,'TEN','BUF'),(5,'CAR','MIN'),(5,'KC','IND'),(5,'DAL','PIT'),(5,'HOU','CLE')]
# Jets get the better of Dallas' and Green Bay's firsts; Dallas keeps the other.
BEST_OF=('DAL','GB','NYJ','DAL')
# Players still on a roster who have retired: removed from rankings and future pay
RETIRED={'00-0030561'}   # Lane Johnson, PHI, announced October 2026
CAP_DATE='December 23, 2026'   # when CAP and TRADED were last checked
# Dead money on the books for players no longer on the team: (2026, 2027), $M. Source: Over the Cap salary cap space page
DEAD={'TEN':(67.13,28.07),'IND':(76.83,42.65),'DET':(35.26,2.15),'ATL':(82.02,26.46),'SF':(61.35,19.40),'LAC':(14.89,.90),'WAS':(29.51,.31),'DAL':(53.08,3.12),'TB':(21.45,1.01),'SEA':(8.85,.93),'CLE':(123.05,51.66),'NYJ':(121.01,.04),'NE':(64.97,8.09),'LV':(62.12,.46),'PIT':(48.61,.69),'DEN':(15.39,5.04),'CIN':(14.48,.37),'NO':(129.59,20.48),'GB':(51.43,9.96),'PHI':(95.01,62.70),'MIN':(65.01,16.01),'JAX':(63.26,.76),'ARI':(110.0,22.65),'NYG':(50.35,3.12),'BUF':(52.33,.46),'BAL':(23.81,.73),'CAR':(30.45,.49),'HOU':(77.85,.64),'MIA':(193.46,57.13),'LA':(15.70,2.70),'CHI':(31.02,.37),'KC':(18.16,.09)}
assert len(DEAD)==32 and len(CAP)==32
