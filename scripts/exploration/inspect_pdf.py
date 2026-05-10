"""Inspect GDPR PDF to understand article heading patterns.

Helps us distinguish real article headings from cross-references
like 'referred to in Article 6'. Run: uv run python scripts/inspect_pdf.py
"""

import re
import sys

from pypdf import PdfReader

sys.path.insert(0, ".")
from app.config import GDPR_PDF_PATH

reader = PdfReader(GDPR_PDF_PATH)
full_text = "\n".join(p.extract_text() or "" for p in reader.pages)

pattern = re.compile(r"Ar\s*t\s*i\s*c\s*l\s*e\s+(\d+)", re.IGNORECASE)
matches = list(pattern.finditer(full_text))
print(f"Total 'Article N' matches: {len(matches)}")

print("\n--- First 10 matches (with surrounding context) ---")
for m in matches[:10]:
    start = max(0, m.start() - 40)
    end = min(len(full_text), m.end() + 40)
    context = full_text[start:end].replace("\n", "|")
    print(f"  Art {m.group(1):>3}: ...{context}...")

print("\n--- Matches 50-55 ---")
for m in matches[50:55]:
    start = max(0, m.start() - 40)
    end = min(len(full_text), m.end() + 40)
    context = full_text[start:end].replace("\n", "|")
    print(f"  Art {m.group(1):>3}: ...{context}...")

# Count unique article numbers to see how many duplicates
from collections import Counter

nums = [int(m.group(1)) for m in matches]
counter = Counter(nums)
print(f"\nUnique article numbers: {len(counter)}")
print(f"Most referenced: {counter.most_common(10)}")
