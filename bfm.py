import h5py
import torch
import numpy as np
import json

BFM_PATH = r"C:\Users\aprav\OneDrive\Desktop\3dmm_project\model2019_bfm.h5"

class BFM:
    def __init__(self, path=BFM_PATH, n_shape=80, n_tex=80):
        print(f"[BFM] Loading model from {path} ...")
        with h5py.File(path, "r") as f:
            
            self.mean_shape  = torch.tensor(f["shape/model/mean"][:],                       dtype=torch.float32)  
            self.basis_shape = torch.tensor(f["shape/model/pcaBasis"][:, :n_shape],         dtype=torch.float32)  
            self.std_shape   = torch.tensor(f["shape/model/pcaVariance"][:n_shape] ** 0.5,  dtype=torch.float32)  

            self.mean_tex    = torch.tensor(f["color/model/mean"][:],                       dtype=torch.float32)
            self.basis_tex   = torch.tensor(f["color/model/pcaBasis"][:, :n_tex],           dtype=torch.float32)
            self.std_tex     = torch.tensor(f["color/model/pcaVariance"][:n_tex] ** 0.5,    dtype=torch.float32)

            self.triangles   = torch.tensor(f["shape/representer/cells"][:].T,              dtype=torch.int64)    

            lmk_raw  = f["metadata/landmarks/json"][()]
            lmk_str  = lmk_raw[0].decode("utf-8") if isinstance(lmk_raw[0], bytes) else lmk_raw[0]
            lmk_data = json.loads(lmk_str)

            lmk_coords  = np.array([e["coordinates"] for e in lmk_data], dtype=np.float32)  
            self.lmk_ids = [e["id"] for e in lmk_data]
            mean_verts   = self.mean_shape.reshape(-1, 3).numpy()

            indices = []
            for coord in lmk_coords:
                dists = np.linalg.norm(mean_verts - coord, axis=1)
                indices.append(int(np.argmin(dists)))
            self.lmk_indices = torch.tensor(indices, dtype=torch.int64)  

        self.n_verts  = self.mean_shape.shape[0]
        self.n_shape  = n_shape
        self.n_tex    = n_tex
        self.n_lmks   = len(indices)

        print(f"[BFM] Vertices : {self.n_verts:,}")
        print(f"[BFM] Triangles: {self.triangles.shape[0]:,}")
        print(f"[BFM] Landmarks: {self.n_lmks}")
        print(f"[BFM] Ready.")

    def decode(self, alpha, beta):
        """
        alpha : (n_shape,) shape coefficients
        beta  : (n_tex,)   texture coefficients
        returns verts (N,3), colors (N,3) both in float32
        """
        verts  = (self.mean_shape  + self.basis_shape  @ (alpha * self.std_shape )).reshape(-1, 3)
        colors = (self.mean_tex    + self.basis_tex    @ (beta  * self.std_tex   )).reshape(-1, 3).clamp(0.0, 1.0)
        return verts, colors

    def get_landmark_verts(self, verts):
        """Extract the 3D positions of landmark vertices from a decoded mesh."""
        return verts[self.lmk_indices]   
