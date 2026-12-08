"""Build the fact set for the plato-key-relations experiment.

Source: the factual relations from Hernandez et al., "Linearity of Relation Decoding in
Transformer Language Models" (github.com/evandez/relations, MIT license), data/factual/*.json.

Each relation's first 3 samples become fixed few-shot demonstrations and are removed from the
test set. Every remaining fact gets the same 3-shot prompt in both models, so the subject key is
read in the same context the model uses to recall the object.

Outputs (next to this script):
  facts.tsv          id, relation, subject, object, prompt (prompt has real newlines escaped as \\n)
  texts_extract.txt  one line per fact for probe-extract, subject marked with U+27E6/U+27E7
                     (the leading space goes inside the span so the subject tokenizes naturally)
Run: python build_facts.py <path to relations/data/factual>
"""
import glob, json, os, sys

OPEN, CLOSE = "⟦", "⟧"
src = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))

def esc(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n")

rows, lines = [], []
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    rel = os.path.basename(f)[:-5]
    d = json.load(open(f, encoding="utf-8"))
    tmpl = d["prompt_templates"][0]
    seen, samples = set(), []
    for x in d["samples"]:
        s, o = x["subject"].strip(), x["object"].strip()
        if not s or not o or s in seen:
            continue
        seen.add(s)
        samples.append((s, o))
    demos, test = samples[:3], samples[3:]
    shots = "".join(tmpl.format(s) + " " + o + ".\n" for s, o in demos)
    i = tmpl.index("{}")
    before, after = tmpl[:i], tmpl[i + 2:]
    for s, o in test:
        prompt = shots + tmpl.format(s)
        if before:  # subject mid-sentence: put the space before it inside the span
            pre = shots + before.rstrip(" ")
            span = " " + s
        else:       # subject starts the line
            pre, span = shots, s
        marked = pre + OPEN + span + CLOSE + after
        assert marked.replace(OPEN, "").replace(CLOSE, "") == prompt, (rel, s)
        fid = len(rows)
        rows.append((fid, rel, s, o, esc(prompt)))
        lines.append(esc(marked))

with open(os.path.join(here, "facts.tsv"), "w", encoding="utf-8", newline="\n") as fo:
    fo.write("id\trelation\tsubject\tobject\tprompt\n")
    for r in rows:
        fo.write("\t".join(map(str, r)) + "\n")
with open(os.path.join(here, "texts_extract.txt"), "w", encoding="utf-8", newline="\n") as fo:
    fo.write("# plato-key-relations: one fact per line, subject marked; see facts.tsv for ids (line order = id)\n")
    fo.write("\n".join(lines) + "\n")
print(f"{len(rows)} facts from {len(set(r[1] for r in rows))} relations")
