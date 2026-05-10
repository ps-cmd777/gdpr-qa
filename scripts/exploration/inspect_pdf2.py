"""Second pass: find article HEADINGS (not cross-references).

Real headings appear at the start of a line, often followed by a title
on the next line. Cross-references appear mid-sentence.

Run: uv run python scripts/inspect_pdf2.py
"""

import re
import sys

from pypdf import PdfReader

sys.path.insert(0, ".")
from app.config import GDPR_PDF_PATH

reader = PdfReader(GDPR_PDF_PATH)
full_text = "\n".join(p.extract_text() or "" for p in reader.pages)

# Try matching "Article N" only when preceded by a newline (i.e. start of line)
heading_pattern = re.compile(
    r"(?:^|\n)\s*Ar\s*t\s*i\s*c\s*l\s*e\s+(\d+)\s*\n",
    re.IGNORECASE,
)
matches = list(heading_pattern.finditer(full_text))
print(f"Heading-style matches: {len(matches)}")

nums = sorted(set(int(m.group(1)) for m in matches))
print(f"Unique article numbers: {len(nums)}")
print(f"Range: {min(nums)} - {max(nums)}")

# Show first 15 with context
print("\n--- First 15 heading matches ---")
for m in matches[:15]:
    end = min(len(full_text), m.end() + 60)
    after = full_text[m.end():end].replace("\n", "|")
    print(f"  Article {m.group(1):>3} -> next line: {after}")

# Check for any gaps in article numbering
expected = set(range(1, 100))
found = set(nums)
missing = sorted(expected - found)
extra = sorted(found - expected)
if missing:
    print(f"\nMissing articles (1-99): {missing}")
if extra:
    print(f"Extra articles (outside 1-99): {extra}")
