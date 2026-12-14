from pathlib import Path, PurePosixPath
import zipfile
import cv2
import numpy as np

class Dataset:
    """Read the supplied archive without changing or extracting originals."""
    def __init__(self, path):
        self.archive = zipfile.ZipFile(path)
        groups = {k:{} for k in ('blur','sharp')}
        for name in self.archive.namelist():
            p = PurePosixPath(name)
            if p.suffix.lower() in ('.jpg','.png','.jpeg') and p.parent.name in groups:
                group = groups[p.parent.name]
                if p.stem in group: raise ValueError(f'Duplicate ID: {p.stem}')
                group[p.stem] = name
        self.groups = groups
        self.ids = sorted(groups['blur'].keys() & groups['sharp'].keys())
    def read(self, key, kind):
        image = cv2.imdecode(np.frombuffer(self.archive.read(self.groups[kind][key]), np.uint8), cv2.IMREAD_COLOR)
        if image is None: raise ValueError(f'Invalid image {key}/{kind}')
        return image
