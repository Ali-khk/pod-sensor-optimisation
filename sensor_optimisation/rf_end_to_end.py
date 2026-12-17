"""
rf_end_to_end.py - Paper III pipeline: forming inputs -> Random Forest -> sparse nodes -> gappy POD -> full field.

RF as in Paper III: one sample per (node, time step), input
    [x0, y0, z0, t, thetaL(t), thetaR(t), dthetaL/dt, dthetaR/dt],  output [ux, uy, uz], 200 trees.
Trained on the 104 design cases at the nodes of a given sensor set, evaluated on the 26 test cases.
"""
import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from common import *


def features(i, sel):
    ang = load_angles(i)
    dang = np.gradient(ang, TIME, axis=0)
    k = len(sel)
    F = np.empty((T, k, 8))
    F[:, :, 0:3] = X0[sel][None]
    F[:, :, 3] = TIME[:, None]
    F[:, :, 4:6] = ang[:, None, :]
    F[:, :, 6:8] = dang[:, None, :]
    return F.reshape(-1, 8)


def targets(i, sel):
    return load_U(i)[:, sel, :].reshape(-1, 3)


def rf_predict_sensors(sel, n_jobs=8, seed=0):
    sel = np.asarray(sel)
    Xtr = np.concatenate([features(i, sel) for i in DESIGN])
    ytr = np.concatenate([targets(i, sel) for i in DESIGN])
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=200, n_jobs=n_jobs, random_state=seed).fit(Xtr, ytr)
    t_train = time.time() - t0
    pred, true = [], []
    t0 = time.time()
    for i in TEST:
        pred.append(rf.predict(features(i, sel)).reshape(T, len(sel), 3))
        true.append(targets(i, sel).reshape(T, len(sel), 3))
    t_pred = (time.time() - t0) / (len(TEST) * T)
    return np.array(pred), np.array(true), t_train, t_pred      # (cases, T, k, 3)


def to_sensor_matrix(A):
    """(cases, T, k, 3) -> (3k, cases*T) in the column order of snapshots(TEST)."""
    c, t, k, _ = A.shape
    return A.reshape(c * t, k * 3).T
