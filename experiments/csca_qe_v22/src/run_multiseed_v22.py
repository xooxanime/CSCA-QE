import sys
from pathlib import Path
root_dir = str(Path(__file__).resolve().parents[3])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from experiments.csca_qe_v22.src.train_v22 import train_v22_experiment

if __name__ == "__main__":
    train_v22_experiment("v22_exp1_attn_focal", epochs=2, batch_size=32, lr=5e-5, seed=43)
    train_v22_experiment("v22_exp1_attn_focal", epochs=2, batch_size=32, lr=5e-5, seed=44)
