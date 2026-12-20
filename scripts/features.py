import numpy as np

# mediapipe pose landmark ids
NOSE = 0
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

# left/right swap order for mirroring
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9]
for i in range(11, 33, 2):
    MIRROR += [i + 1, i]


def mirror(motion):
    # swap left/right joints and flip x
    m = motion[:, MIRROR].copy()
    m[..., 0] *= -1
    return m


def torso_len(w):
    sh = (w[:, L_SH] + w[:, R_SH]) / 2
    hip = (w[:, L_HIP] + w[:, R_HIP]) / 2
    return np.linalg.norm(sh - hip, axis=1).mean()


def normalize(w):
    # hip center, torso length scale, hip line turned to +x (y is vertical)
    hip = (w[:, L_HIP] + w[:, R_HIP]) / 2
    w = (w - hip[:, None]) / torso_len(w)
    v = (w[:, R_HIP] - w[:, L_HIP]).mean(0)
    t = np.arctan2(v[2], v[0])
    c, s = np.cos(t), np.sin(t)
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return w @ rot


def vec_angle(u, v):
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angle(a, b, c):
    # angle at b in degrees
    return vec_angle(a - b, c - b)


def angles(w):
    # 16 per-frame features; p1 flips y so y points up
    L = torso_len(w)
    up = np.array([0.0, 1.0, 0.0])
    sh = (w[:, L_SH] + w[:, R_SH]) / 2
    hip = (w[:, L_HIP] + w[:, R_HIP]) / 2
    ank = (w[:, L_ANK] + w[:, R_ANK]) / 2
    wr = (w[:, L_WR] + w[:, R_WR]) / 2
    f = [
        180 - angle(w[:, L_HIP], w[:, L_KNEE], w[:, L_ANK]),  # knee flexion
        180 - angle(w[:, R_HIP], w[:, R_KNEE], w[:, R_ANK]),
        180 - angle(w[:, L_SH], w[:, L_HIP], w[:, L_KNEE]),  # hip flexion
        180 - angle(w[:, R_SH], w[:, R_HIP], w[:, R_KNEE]),
        vec_angle(sh - hip, up),  # trunk lean
        180 - angle(w[:, L_SH], w[:, L_EL], w[:, L_WR]),  # elbow flexion
        180 - angle(w[:, R_SH], w[:, R_EL], w[:, R_WR]),
        (w[:, L_WR, 1] - hip[:, 1]) / L,  # wrist height over hip
        (w[:, R_WR, 1] - hip[:, 1]) / L,
        (wr[:, 1] - ank[:, 1]) / L,  # wrist height over ankle
        (hip[:, 1] - ank[:, 1]) / L,  # hip height over ankle
        (w[:, L_HEEL, 1] - w[:, L_FOOT, 1]) / L,  # heel lift
        (w[:, R_HEEL, 1] - w[:, R_FOOT, 1]) / L,
        np.linalg.norm(w[:, L_KNEE] - w[:, R_KNEE], axis=1)
        / (np.linalg.norm(w[:, L_ANK] - w[:, R_ANK], axis=1) + 1e-3),  # knee/ankle width
        vec_angle(w[:, NOSE] - sh, sh - hip),  # head forward vs trunk
        (vec_angle(w[:, L_KNEE] - w[:, L_ANK], up)
         + vec_angle(w[:, R_KNEE] - w[:, R_ANK], up)) / 2,  # shin lean
    ]
    return np.stack(f, axis=1)


def with_vel(x):
    v = np.diff(x, axis=0, prepend=x[:1])
    return np.concatenate([x, v], axis=1)


def make_feature(w, kind):
    # w: (T, 33, 3) window -> (T, D)
    T = len(w)
    if kind == "raw":
        return w.reshape(T, 99)
    if kind == "norm":
        return normalize(w).reshape(T, 99)
    if kind == "angle":
        return angles(w)
    if kind == "angle_vel":
        return with_vel(angles(w))
    if kind == "norm_angle":
        return np.concatenate([normalize(w).reshape(T, 99), angles(w)], axis=1)
    if kind == "norm_angle_vel":
        return np.concatenate([normalize(w).reshape(T, 99), with_vel(angles(w))], axis=1)
    raise ValueError(kind)


def smooth(motion, fps=30, window_sec=0.2, polyorder=2):
    # savitzky-golay over time, 0.2 s window (the setting used in assignment 3)
    from scipy.signal import savgol_filter
    window = int(round(window_sec * fps)) // 2 * 2 + 1
    return savgol_filter(motion, window, polyorder, axis=0).astype(np.float32)
