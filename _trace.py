import re, sys
sys.path.insert(0, '.')

NUMERIC_PAT = re.compile(r'^\$?\d[\d,]*(\.\d+)?[KkMm%]?$')

cases = ['3.2 Algorithm', '3.1 Network Model', '1. Introduction', '3.2.1 Route Selection']
for line in cases:
    words = line.split()
    numeric_tokens = sum(1 for w in words if NUMERIC_PAT.fullmatch(w))
    ratio = numeric_tokens / len(words)
    section_prefix = bool(re.match(r'^\d+(\.\d+)*\.?\s+[A-Za-z]', line))
    print(f"{line!r:35s}  words={words}  numeric={numeric_tokens}/{len(words)}  ratio={ratio:.2f}  prefix={section_prefix}")
