"""Print one line per run in results/runs: success (%), 32-step rollout R2, latent std, linear-probe R2 and distance alignment."""
import json, glob
nan = float("nan")
for f in sorted(glob.glob("results/runs/*.json")):
    d = json.load(open(f)); L = d["log"][-1] if d["log"] else {}; g = d.get("diag", {})
    print(f"{d['method']:26s} s{d['seed']} succ {d['success']:5.1f} | r2_32 {L.get('r2_32', nan):6.3f} zstd {L.get('zstd', nan):.3f} | "
          f"probe ag {g.get('probe_r2_agent', nan):.2f} blk {g.get('probe_r2_block', nan):.2f} ang {g.get('probe_r2_angle', nan):.2f} align {g.get('align', nan):.2f}")
