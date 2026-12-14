import argparse
from src.evaluation import run
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',default='dataset/LPBlur.zip'); p.add_argument('--output',default='outputs'); p.add_argument('--count',type=int,default=600); p.add_argument('--validation',type=int,default=100); a=p.parse_args(); run(a.dataset,a.output,a.count,a.validation)
