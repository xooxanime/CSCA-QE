import re

with open("ieee_paper_materials/main.tex", encoding="utf-8") as f:
    main = f.read()
with open("ieee_paper_materials/ieee_equations.tex", encoding="utf-8") as f:
    eqs = f.read()
with open("ieee_paper_materials/ieee_tables.tex", encoding="utf-8") as f:
    tabs = f.read()
with open("ieee_paper_materials/ieee_references.bib", encoding="utf-8") as f:
    bib = f.read()

all_tex = main + "\n" + eqs + "\n" + tabs
labels = re.findall(r"\\label\{([^}]+)\}", all_tex)
refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", all_tex)
cites = []
for c in re.findall(r"\\cite\{([^}]+)\}", all_tex):
    cites.extend([x.strip() for x in c.split(",")])
bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))

print("Labels:", labels)
print("Duplicate labels:", [l for l in set(labels) if labels.count(l) > 1])
print("Missing refs:", [r for r in refs if r not in labels])
print("Missing cites:", [c for c in cites if c not in bib_keys])
print("Unused bib keys:", sorted(bib_keys - set(cites)))
print("Placeholders/TODOs in main.tex:", re.findall(r"(TODO|FIXME|PLACEHOLDER|\[.*?\])", main))
print("Figures included in main.tex:", re.findall(r"\\includegraphics", main))
print("Acknowledgment section in main.tex:", "Acknowledgment" in main or "ACKNOWLEDGMENT" in main)
print("AUPRC in main.tex or ieee_tables.tex:", "AUPRC" in main or "AUPRC" in tabs)
