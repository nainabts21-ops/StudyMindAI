import re
from detectors.headings import is_heading

tests = [
    "3.1 Network Model",
    "3.2 Algorithm",
]

for line in tests:
    print("\n" + "=" * 60)
    print("TEST:", line)

    words = line.split()

    print("words:", words)
    print("word count:", len(words))

    print(
        "multilevel:",
        bool(re.match(r'^\d+(\.\d+)+[\s:]', line))
    )

    print(
        "numeric heading:",
        bool(re.match(
            r'^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z]',
            line
        ))
    )

    print(
        "digits:",
        len(re.findall(r"\d", line))
    )

    print(
        "letters:",
        len(re.findall(r"[A-Za-z]", line))
    )

    print(
        "ends period:",
        line.endswith(".")
    )

    print(
        "result:",
        is_heading(line)
    )