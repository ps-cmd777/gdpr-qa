# Exploration scripts

These are not part of the production pipeline. They were written during 
the ingestion pipeline build to validate the article-detection regex 
empirically.

## inspect_pdf.py
First-pass investigation. Tried a naive `Article \d+` regex against 
the full GDPR PDF text and printed surrounding context for each match.

Result: **394 matches** — far more than GDPR's 99 articles. Most matches 
were cross-references in running prose ("as defined in Article 6"), 
not real article headings.

## inspect_pdf2.py
Follow-up investigation. Tried a stricter regex requiring "Article N" 
to appear on its own line (anchored to newlines), ruling out 
mid-sentence cross-references.

Result: exactly **99 matches** — aligning with GDPR's known article 
count. This pattern was then promoted to the production ingestion 
pipeline at `scripts/ingest.py`.

## Why these are kept

The investigation work is a record of the empirical approach: validate 
patterns against ground truth (the known article count) before 
committing them to production code. Future contributors can rerun 
these scripts if the chunking strategy is ever revisited.