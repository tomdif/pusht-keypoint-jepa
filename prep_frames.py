"""Downsample the dataset's own 224x224 RGB frames to small uint8 arrays for real-frame training (PIX=1).

usage: python prep_frames.py /path/to/pusht_expert_train.h5 [48 64]
writes local_pusht/px48.npy (and px64.npy): [N, RES, RES, 3] uint8, area-downsampled, same row order as pusht_state.npz
(the dataset's rows are already sorted by episode then step; prep_data.py checks this). 2.3M frames: ~6 min on one GPU, 16 GB at 48 px.
"""
import os, sys, time, numpy as np, torch, torch.nn.functional as F, h5py
try: import hdf5plugin  # noqa: F401  (the pixels dataset may use a compression filter that needs it)
except ImportError: pass
src = sys.argv[1]; sizes = [int(x) for x in sys.argv[2:]] or [48]
dev = "cuda" if torch.cuda.is_available() else "cpu"
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_pusht")
P = h5py.File(src, "r")["pixels"]; N = P.shape[0]
outs = {r: np.lib.format.open_memmap(os.path.join(out_dir, f"px{r}.npy"), mode="w+", dtype=np.uint8, shape=(N, r, r, 3)) for r in sizes}
t = time.time(); B = 10000
for i in range(0, N, B):
    x = torch.from_numpy(P[i:i + B]).to(dev).permute(0, 3, 1, 2).float()
    for r, o in outs.items():
        o[i:i + len(x)] = F.interpolate(x, size=(r, r), mode="area").round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    if i % 200000 == 0: print(f"{i}/{N}  {time.time() - t:.0f}s", flush=True)
for o in outs.values(): o.flush()
print("done", {r: os.path.join(out_dir, f"px{r}.npy") for r in sizes})
