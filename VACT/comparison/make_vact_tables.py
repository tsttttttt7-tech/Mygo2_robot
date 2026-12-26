"""vact_tables.npz: the fixed directions of texture_features.py, learned from the 11 recordings without marked layers."""
from bench import *
T = pickle.load(open(os.path.join(CACHE, "tables.pkl"), "rb"))
np.savez_compressed(sys.argv[1], **{f"{k}_{b}": T[k][a].astype(np.float32 if a != "mu" else np.float64) for k in ("lbp", "haralick", "hog") for a, b in (("to", "directions"), ("mu", "mean"), ("noise", "noise"), ("between", "between"))})
