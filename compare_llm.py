"""Side-by-side per-question comparison of result files (refused / keyword-correct per question).
Usage: python compare_llm.py results/a.json results/b.json [...]
Totals split by whether the evidence chunk was in the prompt (hit) or not.
"""
import sys, json
files = sys.argv[1:]
data = [{r["id"]: r for r in json.load(open(f, encoding="utf-8"))["rows"]} for f in files]
ids = list(data[0])
print(f"{'id':<5}{'hit':<5}" + "".join(f"{f.split('/')[-1][:24]:<28}" for f in files))
print(f"{'':<10}" + "".join(f"{'refused  correct':<28}" for _ in files))
for q in ids:
    r0 = data[0][q]
    if r0["type"] != "answerable":
        continue
    line = f"{q:<5}{'yes' if r0['hit'] else 'NO':<5}"
    for d in data:
        runs = d[q]["runs"]; n = len(runs)
        ref = sum(o["refused"] for o in runs)
        cor = sum((not o["refused"]) and o["has_keyword"] for o in runs)
        line += f"{str(ref)+'/'+str(n):<9}{str(cor)+'/'+str(n):<19}"
    print(line)
print()
for f, d in zip(files, data):
    ans = [r for r in d.values() if r["type"] == "answerable"]
    hit = [o for r in ans if r["hit"] for o in r["runs"]]
    miss = [o for r in ans if not r["hit"] for o in r["runs"]]
    un = [o for r in d.values() if r["type"] == "unanswerable" for o in r["runs"]]
    print(f"{f.split('/')[-1]}")
    print(f"   refused with evidence in prompt: {sum(o['refused'] for o in hit)}/{len(hit)}   keyword-correct (all answerable): {sum((not o['refused']) and o['has_keyword'] for r in ans for o in r['runs'])}/{sum(len(r['runs']) for r in ans)}")
    print(f"   refused with evidence NOT in prompt: {sum(o['refused'] for o in miss)}/{len(miss)}   unanswerable refused: {sum(o['refused'] for o in un)}/{len(un)}")