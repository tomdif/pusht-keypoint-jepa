"""3D PCA of the latent space from tools/pca_latents.py output.
usage: python tools/plot_pca3d.py latents.npz out.png"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = np.load(sys.argv[1], allow_pickle=True); Z, S = D["Z"], D["S"]
mu = Z.mean(0); U, sv, Vt = np.linalg.svd(Z - mu, full_matrices=False); P = Vt[:3].T
ev = sv ** 2 / (sv ** 2).sum(); X = (Z - mu) @ P
for k in range(3):
    c = [abs(np.corrcoef(X[:, k], f)[0, 1]) for f in (S[:, 0], S[:, 1], S[:, 2], S[:, 3], np.cos(S[:, 4]), np.sin(S[:, 4]))]
    print(f"PC{k+1} var {ev[k]:.2f} |corr| agent x,y {c[0]:.2f} {c[1]:.2f} block x,y {c[2]:.2f} {c[3]:.2f} angle cos,sin {c[4]:.2f} {c[5]:.2f}")
plt.style.use("dark_background")
fig = plt.figure(figsize=(18, 6.4), dpi=150)
panels = [("block angle (rad)", np.mod(S[:, 4], 2 * np.pi), "hsv", True),
          ("block x position", S[:, 2], "viridis", False),
          ("agent x position", S[:, 0], "plasma", False)]
for i, (name, col, cmap, traj) in enumerate(panels):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d"); ax.set_facecolor("black")
    sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=col, cmap=cmap, s=4, alpha=0.8, linewidths=0)
    if traj:
        for t in list(D["T"])[:3]:
            Y = (np.asarray(t, float) - mu) @ P; ax.plot(Y[:, 0], Y[:, 1], Y[:, 2], color="white", lw=1.6, alpha=0.95)
            ax.scatter(*Y[0], color="lime", s=40, depthshade=False); ax.scatter(*Y[-1], color="red", s=40, depthshade=False)
    ax.set_title(f"colored by {name}", fontsize=13, pad=4)
    for a, l in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), range(3)): a(f"PC{l+1} ({100*ev[l]:.0f}%)", fontsize=9, labelpad=-6)
    ax.tick_params(labelsize=0, length=0)
    ax.grid(False)
    for p in (ax.xaxis, ax.yaxis, ax.zaxis): p.pane.fill = False; p.pane.set_edgecolor("#444"); p.line.set_color("#666")
    ax.view_init(elev=22, azim=-58 + 0 * i)
    cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.08); cb.ax.tick_params(labelsize=8); cb.set_label(name, fontsize=9)
fig.suptitle("3D PCA of the keypoint JEPA latent  (32-d, 429k-param model, seed 0, 6,000 held-out frames)", fontsize=15, y=0.97)
fig.text(0.5, 0.905, "PC1 ≈ horizontal positions (agent + block)   ·   PC2 ≈ vertical positions   ·   PC3 partly block angle (|r| ≈ 0.45)      |      white: 3 held-out episodes (green = start, red = end)",
         ha="center", fontsize=10.5, color="#bbbbbb")
plt.tight_layout(rect=(0, 0, 1, 0.89)); plt.savefig(sys.argv[2], facecolor="black"); print("wrote", sys.argv[2])
