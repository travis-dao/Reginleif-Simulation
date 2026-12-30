import pickle, sys
from pathlib import Path
import numpy as np

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))
from movement import StateEstimator, EstimatorConfig   # adjust to your module path

with open(PYTHON_DIR / "sim" / "log" / "est_replay.pkl", "rb") as f:
    LOG = pickle.load(f)


def evaluate(params):
    cur = {}
    est = StateEstimator(EstimatorConfig(
        foot_rel_body_fn=lambda: cur["r"],
        stance_fn=lambda: cur["stance"], 
        **params))
    ev, ez = [], []
    for dt, imu, r, stance, p, v, active, trust_s in LOG:
        cur.update(r=r, stance=stance)
        est.cfg.touchdown_trust_s = trust_s     # same override as Core.estimate()
        if not est.initialized:
            est.reset(p, v, imu)
            continue
        s = est.update(dt, imu)
        if active:
            ev.append(s.linear_vel - v)
            ez.append(s.pos[2] - p[2])
    v_rmse = np.sqrt(np.mean(np.sum(np.square(ev), axis=1)))
    z_rmse = np.sqrt(np.mean(np.square(ez)))
    cost = v_rmse / 0.05 + z_rmse / 0.01      # 5 cm/s counts the same as 1 cm
    return cost, v_rmse, z_rmse


best = dict(process_pos=0.05, process_vel_accel=0.1, process_foot=1.0,
            meas_foot_pos=0.001, meas_foot_vel=0.1, meas_foot_height=0.001,
            high_suspect=100.0)
best_score = evaluate(best)
print("start (cost, v_rmse, z_rmse):", best_score)

rng = np.random.default_rng(0)
for i in range(300):
    cand = {k: v * 10 ** rng.normal(0, 0.25) for k, v in best.items()}
    score = evaluate(cand)
    if score[0] < best_score[0]:
        best, best_score = cand, score
        print(i, np.round(score, 4))

# Copy ALL of these into Core: they were tuned together
print("\nbest (cost, v_rmse, z_rmse):", np.round(best_score, 4))
for k, v in {**best}.items():
    print(f"    {k}={'np.inf' if np.isinf(v) else f'{v:.3g}'},")