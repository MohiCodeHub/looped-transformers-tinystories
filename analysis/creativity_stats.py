# Experiment 2, part 2: automatic diversity measures + (once graded) unblinded grade comparison.
#   python creativity_stats.py [scores.json]
import json, os, random, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "results", "eval")
stories = [json.loads(l) for l in open(os.path.join(EVAL, "creativity_stories.jsonl"))]
MODELS = ["cont_k1", "scratch_k4", "conv_k4"]

def words(s):
    return s["story"][len(s["prompt"]):].split()        # the model's continuation only

def ngrams(ws, n):
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]

print("Automatic measures (continuation only)")
print(f"{'model':<11} {'words':>6} {'hit cap':>8} {'distinct-1':>11} {'distinct-2':>11} {'distinct-3':>11} {'repeat-4g':>10}")
for m in MODELS:
    ss = [s for s in stories if s["model"] == m]
    ws = [words(s) for s in ss]
    cut = [w[:80] for w in ws]                           # equal length: distinct-n depends on length
    dist = []
    for n in (1, 2, 3):
        grams = [g for w in cut for g in ngrams(w, n)]
        dist.append(len(set(grams)) / len(grams))
    # within-story repetition: share of 4-grams that already occurred earlier in the same story
    rep = sum(sum(c - 1 for c in Counter(ngrams(w, 4)).values()) / max(1, len(ngrams(w, 4))) for w in ws) / len(ws)
    capped = sum(len(w) > 200 for w in ws)               # ~300 tokens: likely cut off, not ended
    print(f"{m:<11} {sum(map(len, ws)) / len(ws):>6.0f} {capped:>8} {dist[0]:>11.3f} {dist[1]:>11.3f} {dist[2]:>11.3f} {rep:>10.3f}")

if len(sys.argv) < 2:
    sys.exit()
scores = json.load(open(sys.argv[1]))
key = json.load(open(os.path.join(EVAL, "creativity_key.json")))
per = {m: {"grammar": [], "consistency": [], "creativity": []} for m in MODELS}
wins = Counter()
for p, labels in key.items():
    for lab, m in labels.items():
        for c in per[m]:
            per[m][c].append(scores[p][lab][c])
    wins[labels[scores[p]["creativity_rank"][0]]] += 1

print("\nBlind grades, mean over 50 prompts (1-10)")
print(f"{'model':<11} {'grammar':>8} {'consistency':>12} {'creativity':>11} {'ranked most creative':>21}")
for m in MODELS:
    g, c, r = (sum(per[m][k]) / len(per[m][k]) for k in ("grammar", "consistency", "creativity"))
    print(f"{m:<11} {g:>8.2f} {c:>12.2f} {r:>11.2f} {wins[m]:>18}/50")

# Paired comparison with the control, same prompt: mean difference, bootstrap 95% CI, sign test.
def sign_test_p(pos, neg):
    from math import comb
    n, k = pos + neg, min(pos, neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0

rng = random.Random(0)
print("\nPaired vs control (looped minus control, per prompt)")
for m in MODELS[1:]:
    for crit in ("grammar", "consistency", "creativity"):
        d = [a - b for a, b in zip(per[m][crit], per["cont_k1"][crit])]
        boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
        pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
        print(f"  {m:<11} {crit:<12} mean diff {sum(d) / len(d):+.2f}  95% CI [{boots[250]:+.2f}, {boots[9750]:+.2f}]  "
              f"better/worse/tie {pos}/{neg}/{len(d) - pos - neg}  sign-test p={sign_test_p(pos, neg):.3f}")
