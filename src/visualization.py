from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def comparison(items,path,title):
    fig,axes=plt.subplots(1,len(items),figsize=(2.5*len(items),2.5))
    for ax,(name,img) in zip(axes,items.items()):
        ax.imshow(img,cmap='gray',vmin=0,vmax=255); ax.set_title(name.replace('_',' '),fontsize=9); ax.axis('off')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=140); plt.close(fig)

def histogram(items,path):
    fig,ax=plt.subplots(figsize=(9,4))
    for name,img in items.items(): ax.plot(np.bincount(img.ravel(),minlength=256)/img.size,label=name)
    ax.set(xlabel='Intensity',ylabel='Relative frequency',title='Grayscale intensity distributions'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path,dpi=140); plt.close(fig)

def charts(summary,out):
    for metric in ('MSE','PSNR','SSIM'):
        fig,ax=plt.subplots(figsize=(9,4)); s=summary[metric]; ax.barh(s.index.str.replace('_',' '),s); ax.set_xlabel(metric); ax.set_title('Held-out test mean '+metric); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=140); plt.close(fig)
