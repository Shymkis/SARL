"""Pre-flight LaTeX check: undefined refs, missing cites, missing graphics, includes.

Run from dissertation/ root. Standalone, no LaTeX install required.
"""
import os, re, glob

tex_files = sorted(glob.glob('**/*.tex', recursive=True))
print(f'Scanning {len(tex_files)} tex files...')

labels = {}
refs = []
cites = []
graphics = []
includes = []

LABEL_RE = re.compile(r'\\label\{([^}]+)\}')
REF_RE = re.compile(r'\\(?:ref|Cref|cref|eqref|pageref|nameref|autoref)\{([^}]+)\}')
CITE_RE = re.compile(r'\\cite[a-zA-Z*]*(?:\[[^\]]*\])?\{([^}]+)\}')
GRAPHIC_RE = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}')
INCLUDE_RE = re.compile(r'\\(?:include|input)\{([^}]+)\}')
COMMENT_RE = re.compile(r'(?<!\\)%.*$')

for tf in tex_files:
    with open(tf, encoding='utf-8', errors='replace') as f:
        for ln, line in enumerate(f, 1):
            stripped = COMMENT_RE.sub('', line)
            for m in LABEL_RE.finditer(stripped):
                lab = m.group(1)
                if lab in labels:
                    print(f'DUPLICATE LABEL: "{lab}" at {tf}:{ln} (also at {labels[lab][0]}:{labels[lab][1]})')
                labels[lab] = (tf, ln)
            for m in REF_RE.finditer(stripped):
                refs.append((m.group(1), tf, ln))
            for m in CITE_RE.finditer(stripped):
                for key in m.group(1).split(','):
                    cites.append((key.strip(), tf, ln))
            for m in GRAPHIC_RE.finditer(stripped):
                graphics.append((m.group(1), tf, ln))
            for m in INCLUDE_RE.finditer(stripped):
                includes.append((m.group(1), tf, ln))

print()
print('=== SUMMARY ===')
print(f'  labels:     {len(labels)}')
print(f'  refs:       {len(refs)}')
print(f'  cites:      {len(cites)} (deduped: {len(set(c[0] for c in cites))})')
print(f'  graphics:   {len(graphics)}')
print(f'  includes:   {len(includes)}')

print()
print('=== UNDEFINED REFS ===')
undef = [(lab, f, l) for lab, f, l in refs if lab not in labels]
if undef:
    for lab, f, l in undef:
        print(f'  {f}:{l}  ref to undefined "{lab}"')
else:
    print('  none')

bib_keys = set()
bib_path = 'MyBibliography.bib'
if os.path.exists(bib_path):
    with open(bib_path, encoding='utf-8', errors='replace') as f:
        bib_keys = set(re.findall(r'@\w+\{([^,\s]+),', f.read()))
    print()
    print('=== BIB ===')
    print(f'  found {len(bib_keys)} entries in MyBibliography.bib')
    missing = sorted(set(c[0] for c in cites) - bib_keys)
    if missing:
        print(f'  CITES MISSING FROM BIB ({len(missing)}):')
        first_use = {}
        for k, f, l in cites:
            if k not in first_use:
                first_use[k] = (f, l)
        for k in missing:
            f, l = first_use[k]
            print(f'    {k}  (first used: {f}:{l})')
    else:
        print('  all cites resolve')
else:
    print(f'  WARNING: {bib_path} not found')

print()
print('=== MISSING GRAPHICS FILES ===')
missing_g = []
for path, f, l in graphics:
    if any(os.path.exists(path + ext) for ext in ['', '.pdf', '.png', '.jpg', '.jpeg', '.eps']):
        continue
    missing_g.append((path, f, l))
if missing_g:
    for p, f, l in missing_g:
        print(f'  {f}:{l}  graphic "{p}" not found')
else:
    print('  all graphics resolve')

print()
print('=== MISSING INCLUDE FILES ===')
missing_i = []
for path, f, l in includes:
    if not (os.path.exists(path) or os.path.exists(path + '.tex')):
        missing_i.append((path, f, l))
if missing_i:
    for p, f, l in missing_i:
        print(f'  {f}:{l}  include "{p}" not found')
else:
    print('  all includes resolve')
