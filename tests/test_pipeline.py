import unittest,numpy as np
from src import enhancement as e
from src.metrics import measure
from src.preprocessing import grayscale
from config import GRID
class PipelineTests(unittest.TestCase):
    def test_methods(self):
        x=np.random.default_rng(42).integers(0,256,(112,224),dtype=np.uint8)
        for name,grid in GRID.items():
            for p in grid:
                y=getattr(e,name)(x,**p); self.assertEqual(y.shape,x.shape); self.assertEqual(y.dtype,x.dtype)
    def test_metrics(self):
        x=np.zeros((112,224),np.uint8); self.assertEqual(measure(x,x)['SSIM'],1); self.assertEqual(measure(x,x)['MSE'],0); self.assertEqual(measure(x,x+10)['MSE'],100)
    def test_gray(self):
        self.assertEqual(grayscale(np.zeros((112,224,3),np.uint8)).shape,(112,224))
