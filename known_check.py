"""Which facts does a model know? Greedy completion of each 3-shot prompt through a running
llama-server (started by run_all.ps1), scored against the object.

Usage: python known_check.py <model_tag> [port]
Writes known_<model_tag>.tsv: id, correct (1/0), first line of the completion.
Standard library only. If LLAMA_API_KEY is set in the environment, it is sent as a bearer token.
"""
import csv, json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

tag = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8091
here = os.path.dirname(os.path.abspath(__file__))
url = f"http://127.0.0.1:{port}/completion"
key = os.environ.get("LLAMA_API_KEY", "")

facts = []
with open(os.path.join(here, "facts.tsv"), encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        r["prompt"] = r["prompt"].replace("\\n", "\n").replace("\\\\", "\\")
        facts.append(r)

def norm(s):
    s = s.lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s.,;:!\"']+$", "", s)
    return re.sub(r"\s+", " ", s)

def score(out, obj):
    first = norm(out.split("\n")[0])
    o = norm(obj)
    if not first:
        return 0
    return int(first.startswith(o) or (len(first) >= 4 and o.startswith(first)))

def ask(r):
    body = json.dumps({"prompt": r["prompt"], "n_predict": 12, "temperature": 0,
                       "top_k": 1, "cache_prompt": True}).encode()
    hdr = {"Content-Type": "application/json"}
    if key:
        hdr["Authorization"] = "Bearer " + key
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=body, headers=hdr)
            with urllib.request.urlopen(req, timeout=120) as resp:
                out = json.loads(resp.read())["content"]
            return r["id"], score(out, r["object"]), out.split("\n")[0].strip()
        except Exception as e:
            err = e
            time.sleep(2)
    raise RuntimeError(f"fact {r['id']}: {err}")

t0 = time.time()
rows = []
with ThreadPoolExecutor(4) as ex:
    for i, row in enumerate(ex.map(ask, facts)):
        rows.append(row)
        if (i + 1) % 500 == 0:
            done = sum(x[1] for x in rows)
            print(f"  {tag}: {i+1}/{len(facts)}  correct so far {done/(i+1):.1%}  {time.time()-t0:.0f}s", flush=True)

with open(os.path.join(here, f"known_{tag}.tsv"), "w", encoding="utf-8", newline="\n") as f:
    f.write("id\tcorrect\toutput\n")
    for fid, c, out in rows:
        f.write(f"{fid}\t{c}\t{out.replace(chr(9), ' ')}\n")
print(f"{tag}: {sum(x[1] for x in rows)}/{len(rows)} correct, {time.time()-t0:.0f}s")
