import random,json
from pathlib import Path
import cv2,numpy as np,pandas as pd
from config import GRID,SEED
from src import enhancement as e
from src.dataset_loader import Dataset
from src.preprocessing import grayscale
from src.metrics import measure
from src.visualization import comparison,histogram,charts

def run(archive,out,count=600,validation=100):
    cv2.setNumThreads(1)
    out=Path(out)
    for folder in ('grayscale/blur','grayscale/sharp','comparisons','histograms','charts','results',*[f'enhanced/{m}' for m in GRID]): (out/folder).mkdir(parents=True,exist_ok=True)
    ds=Dataset(archive); ids=ds.ids.copy(); random.Random(SEED).shuffle(ids)
    pairs={}; skipped=[]
    for key in ids:
        try: pairs[key]=tuple(grayscale(ds.read(key,k)) for k in ('blur','sharp'))
        except (ValueError, OSError, cv2.error) as exc: skipped.append(str(exc)); continue
        if pairs[key][0].shape != pairs[key][1].shape: skipped.append(key+": shape mismatch"); del pairs[key]; continue
        if len(pairs)==count: break
    if len(pairs)<count or not 0<validation<count: raise ValueError('Insufficient valid pairs or invalid split')
    val=list(pairs)[:validation]; test=list(pairs)[validation:]
    pd.DataFrame({'id':list(pairs),'split':['validation']*validation+['test']*len(test)}).to_csv(out/'results/split.csv',index=False)
    params={}; trials=[]
    for name,grid in GRID.items():
        scores=[]
        for p in grid:
            score=float(np.mean([measure(getattr(e,name)(pairs[k][0],**p),pairs[k][1])['SSIM'] for k in val])); scores.append(score); trials.append({'method':name,'parameters':json.dumps(p),'SSIM':score})
        params[name]=grid[int(np.argmax(scores))]; print(name,params[name],flush=True)
    pd.DataFrame(trials).to_csv(out/'results/validation.csv',index=False)
    (out/'results/parameters.json').write_text(json.dumps(params,indent=2))
    rows=[]; examples=set(test[:10]); dark=sorted(test,key=lambda k:pairs[k][0].mean())[:max(1,len(test)//4)]; examples.update(dark[:2])
    for key in test:
        x,y=pairs[key]; items={'blurred':x,'sharp reference':y}
        cv2.imwrite(str(out/f'grayscale/blur/{key}.png'),x); cv2.imwrite(str(out/f'grayscale/sharp/{key}.png'),y)
        for name,p in params.items():
            img=getattr(e,name)(x,**p); items[name]=img; cv2.imwrite(str(out/f'enhanced/{name}/{key}.png'),img)
        for name,img in items.items():
            if name=='sharp reference': continue
            rows.append({'id':key,'method':name,'brightness_group':'darkest quartile' if key in dark else 'other','input_mean':float(x.mean()),**measure(img,y)})
        if key in examples:
            comparison(items,out/f'comparisons/{key}.png',key); histogram(items,out/f'histograms/{key}.png')
    df=pd.DataFrame(rows); df.to_csv(out/'results/per_image.csv',index=False); summary=df.groupby('method')[['MSE','PSNR','SSIM']].mean(); summary.to_csv(out/'results/summary.csv'); df.groupby(['brightness_group','method'])[['MSE','PSNR','SSIM']].mean().to_csv(out/'results/brightness.csv'); charts(summary,out/'charts')
    (out/'results/audit.json').write_text(json.dumps({'blur_files':len(ds.groups['blur']),'sharp_files':len(ds.groups['sharp']),'matched_ids':len(ds.ids),'unmatched_blur':len(ds.groups['blur'].keys()-ds.groups['sharp'].keys()),'unmatched_sharp':len(ds.groups['sharp'].keys()-ds.groups['blur'].keys()),'skipped':skipped,'validation':len(val),'test':len(test),'seed':SEED,'examples':sorted(examples),'dark_examples':dark[:2]},indent=2)); print(summary)
