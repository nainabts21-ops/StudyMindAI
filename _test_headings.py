import sys
sys.path.insert(0, '.')
from detectors.headings import is_heading
from detectors.formulas import is_formula

tests = [
    # Should NOT be headings — math fragments
    ('N-1',                          False),
    ('Di(N) + Di(t + 1)',            False),
    ('N-1Di(N)',                     False),
    ('x + y',                        False),
    ('f(x) = 0',                     False),
    # Should BE headings — academic numbered
    ('1. Introduction',              True),
    ('2. Related Work',              True),
    ('3. Proposed Method',           True),
    ('3.1 Network Model',            True),
    ('3.2 Algorithm',                True),
    ('I. INTRODUCTION',              True),
    ('II. RELATED WORK',             True),
    ('III. PROPOSED METHOD',         True),
    ('ABSTRACT',                     True),
    ('INTRODUCTION',                 True),
    # Should NOT be headings — numbered LIST items
    ('1) First, preprocess the data.',  False),
    ('2) Train the model.',             False),
    ('1. First preprocess the data.',   False),
    # Existing legitimate headings
    ('Input/Output Format',          True),
    ('K-Means Clustering',           True),
    ('Decision Trees',               True),
    ('What is Stacking?',            True),
]

print('{:<42} {:>8} {:>8} {:>4}'.format('Test', 'Expected', 'Got', 'OK'))
print('-' * 67)
all_ok = True
for text, expected in tests:
    got = is_heading(text)
    ok = got == expected
    if not ok:
        all_ok = False
    marker = '   ' if ok else 'XX '
    print('{:<42} {:>8} {:>8} {:>4}'.format(
        marker + text[:39],
        str(expected), str(got), 'YES' if ok else 'NO'))

print()
print('All correct' if all_ok else 'FAILURES ABOVE')
