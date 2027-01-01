"""Deterministic image descriptors: gradient shape + spatial RGB appearance."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from .preprocessing import normalize

class SignFeatures(TransformerMixin, BaseEstimator):
    """324 HOG-like block features + 192 pooled RGB features = 516 features.

    Orientation voting is bilinear in angle, with overlapping, L2-Hys-normalized
    2×2 blocks of 8×8 cells. RGB means preserve the sign's color and layout.
    No information is learned across images in this transform.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim != 4:
            raise ValueError("Expected batch of RGB images")
        if len(X) == 0:
            return np.empty((0, 516), np.float32)
        return np.concatenate([self._chunk(X[i:i+512]) for i in range(0, len(X), 512)])

    @staticmethod
    def _chunk(X):
        x = normalize(X)
        n = len(x)
        gray = x @ np.array([.299, .587, .114], np.float32)
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:,:,1:-1] = gray[:,:,2:] - gray[:,:,:-2]
        gy[:,1:-1,:] = gray[:,2:,:] - gray[:,:-2,:]
        mag = np.hypot(gx, gy)
        angle = (np.arctan2(gy, gx) % np.pi) * (9 / np.pi)
        low = np.floor(angle).astype(np.int32)
        weight = angle - low
        hist = np.empty((n,4,4,9), np.float32)
        for b in range(9):
            votes = mag * (((low % 9)==b)*(1-weight) + (((low+1)%9)==b)*weight)
            hist[...,b] = votes.reshape(n,4,8,4,8).sum(axis=(2,4))
        blocks = []
        for i in range(3):
            for j in range(3):
                block = hist[:,i:i+2,j:j+2,:].reshape(n,36)
                block = block / np.sqrt((block**2).sum(axis=1, keepdims=True) + 1e-6)
                block = np.minimum(block, .2)
                block = block / np.sqrt((block**2).sum(axis=1, keepdims=True) + 1e-6)
                blocks.append(block)
        rgb = x.reshape(n,8,4,8,4,3).mean(axis=(2,4)).reshape(n,192)
        return np.concatenate([*blocks, rgb], axis=1).astype(np.float32)
