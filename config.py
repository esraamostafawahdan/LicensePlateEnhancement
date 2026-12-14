SEED = 42
GRID = {'histogram_equalization':[{}], 'clahe':[{'clip':c,'tile':t} for c in (1,2,3) for t in (4,8)], 'gamma_correction':[{'gamma':g} for g in (.6,.8,1.2,1.5)], 'unsharp_masking':[{'sigma':s,'amount':a} for s in (.8,1.5,2.5) for a in (.5,1,1.5)], 'wiener_filtering':[{'size':s,'noise':n} for s in (3,5,7) for n in (10,50,150)]}
