"""T1 分數矩陣後處理（[題, 候選]，越大越像）。純 numpy。

A 組（修 hub，三選一）：csls（現行）、asnorm、dsl。
k-reciprocal 疊在 A 之後（需要題–題、候選–候選相似度）。
B 組：whiten（作用在單盤 embedding，抽完 embedding 後、算分數前）。
"""
from __future__ import annotations

import numpy as np


def _z(a, axis):
    mu = a.mean(axis=axis, keepdims=True); sd = a.std(axis=axis, keepdims=True)
    return (a - mu) / np.maximum(sd, 1e-12)


def sym_z(a):
    return 0.5 * (_z(a, 1) + _z(a, 0))


def csls(a, k=20):
    """與 l1_symbolic_solve.csls 相同。"""
    b = sym_z(np.asarray(a, np.float64))
    nq, nc = b.shape
    rq = np.partition(b, nc - k, axis=1)[:, -k:].mean(1)
    cc = np.partition(b, nq - k, axis=0)[-k:, :].mean(0)
    return 2.0 * b - rq[:, None] - cc[None, :]


def asnorm(a, k=50):
    """Adaptive S-norm：題側 top-k 與候選側 top-k 的平均／標準差各做 z，再平均。"""
    b = np.asarray(a, np.float64)
    nq, nc = b.shape
    tq = np.partition(b, nc - k, axis=1)[:, -k:]
    tc = np.partition(b, nq - min(k, nq), axis=0)[-min(k, nq):, :]
    zq = (b - tq.mean(1, keepdims=True)) / np.maximum(tq.std(1, keepdims=True), 1e-12)
    zc = (b - tc.mean(0, keepdims=True)) / np.maximum(tc.std(0, keepdims=True), 1e-12)
    return 0.5 * (zq + zc)


def dsl(a, t=10.0):
    """Dual softmax：沿候選軸（每個候選對所有題）softmax，乘回原分數的 softmax（log 空間相加）。"""
    b = sym_z(np.asarray(a, np.float64)) * t
    lr = b - np.logaddexp.reduce(b, axis=1, keepdims=True)
    lc = b - np.logaddexp.reduce(b, axis=0, keepdims=True)
    return lr + lc


def krecip(s_qc, s_qq, s_cc, k1=20, k2=6, lam=0.3):
    """k-reciprocal 重排（Zhong 2017）於題+候選全矩陣。回傳越大越好的分數。"""
    nq, nc = s_qc.shape
    S = np.block([[s_qq, s_qc], [s_qc.T, s_cc]]).astype(np.float64)
    n = len(S)
    rank = np.argsort(-S, axis=1)
    V = np.zeros((n, n), np.float64)
    top = rank[:, :k1 + 1]
    for i in range(n):
        fwd = top[i]
        recip = fwd[np.any(top[fwd] == i, axis=1)]
        exp = list(recip)
        for j in recip:
            cand = top[j, :int(round(k1 / 2)) + 1]
            cr = cand[np.any(top[cand, :int(round(k1 / 2)) + 1] == j, axis=1)]
            if len(np.intersect1d(cr, recip)) > 2 / 3 * len(cr):
                exp.extend(cr)
        exp = np.unique(exp)
        w = np.exp(S[i, exp] - S[i, exp].max())
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(n)])
    Vq, Vc = V[:nq], V[nq:]
    inter = np.minimum(Vq[:, None, :], Vc[None, :, :]).sum(-1) if nq * nc * n < 4e8 else _min_sum(Vq, Vc)
    jac = 1.0 - inter / np.maximum(2.0 - inter, 1e-12)
    base = sym_z(s_qc)
    return (1 - lam) * (-jac) * base.std() / max(jac.std(), 1e-12) + lam * base


def _min_sum(Vq, Vc):
    out = np.empty((len(Vq), len(Vc)))
    for i in range(len(Vq)):
        out[i] = np.minimum(Vq[i][None, :], Vc).sum(1)
    return out


def whiten_fit(x, alpha=0.5, eps=1e-6):
    mu = x.mean(0)
    cov = np.cov((x - mu).T)
    w, U = np.linalg.eigh(cov)
    W = U @ np.diag((np.maximum(w, 0) + eps) ** (-alpha)) @ U.T
    return mu, W


def whiten_apply(x, mu, W):
    y = (x - mu) @ W
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)


def hungarian_boost(a):
    """一對一指派：每題指派一位不同候選（最大化總分），被指派者排第 1，其餘照原分數。"""
    from scipy.optimize import linear_sum_assignment
    b = np.asarray(a, np.float64)
    r, c = linear_sum_assignment(-sym_z(b))
    out = b.copy()
    out[r, c] = b.max() + 1.0
    return out


def row_z(a):
    return _z(np.asarray(a, np.float64), 1)
