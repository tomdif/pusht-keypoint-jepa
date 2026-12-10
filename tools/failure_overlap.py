"""Per-episode failure overlap at d=25: real simulator vs oracle vs the 6 recipe seeds (run from the repo root)."""
import json,glob,collections
sim={}
for f in glob.glob("results/episodes/sim_[0-9]*.txt"):
    for l in open(f):
        if l.startswith("EP"): _,r,o=l.split(); sim[int(r)]=int(o)
print("sim n",len(sim),"succ",sum(sim.values()))
def load(p):
    d=json.load(open(p)); return dict(zip(d["rows"],d["ok"]))
rec=[load(f) for f in sorted(glob.glob("results/episodes/rec_s*.json"))]
ora=[load(f) for f in sorted(glob.glob("results/episodes/oracle_s*.json"))]
print("rec",[sum(r.values()) for r in rec],"oracle",[sum(r.values()) for r in ora])
rows=sorted(sim)
fails_rec=collections.Counter(r for d in rec for r in rows if not d[r])
simfail=[r for r in rows if not sim[r]]
print("sim fails",simfail,"rec fail counts on them",[fails_rec[r] for r in simfail],"oracle",[sum(not o[r] for o in ora) for r in simfail])
hist=collections.Counter(fails_rec[r] for r in rows); print("rec fail-count hist (#seeds failing: #episodes)",sorted(hist.items()))
oh=collections.Counter(sum(not o[r] for o in ora) for r in rows); print("oracle fail hist",sorted(oh.items()))
both=[r for r in rows if fails_rec[r]>=4]; print("rec>=4/6 fails",len(both),"of which sim fail",sum(not sim[r] for r in both),"oracle fail(any)",sum(any(not o[r] for o in ora) for r in both))
# majority-vote ensemble upper bound
print("any-seed success (oracle-of-seeds)",sum(fails_rec[r]<6 for r in rows))
