"""Debug: why does the section extractor fail on Workiva filings after
the cleaner fix?"""
import re
from src.parse.cleaner import html_to_text
from src.common.config import load_section_specs

path = r"data\raw\0000003570\0000003570-18-000057\cei2017form10ka.htm"

html = open(path, encoding="utf-8", errors="replace").read()
text = html_to_text(html)

print(f"Cleaned text length: {len(text)}")
print(f"Line count: {len(text.splitlines())}\n")

# Search for header-like patterns directly
print("--- Searching for 'item 1a' in cleaned text ---")
for m in re.finditer(r"item\s*1a", text, re.IGNORECASE):
    ctx_start = max(0, m.start() - 50)
    ctx_end = min(len(text), m.end() + 100)
    print(f"  @ pos {m.start()}: ...{text[ctx_start:ctx_end]!r}...")

print("\n--- Searching for 'risk factors' in cleaned text ---")
for m in re.finditer(r"risk\s*factors", text, re.IGNORECASE):
    ctx_start = max(0, m.start() - 50)
    ctx_end = min(len(text), m.end() + 50)
    print(f"  @ pos {m.start()}: ...{text[ctx_start:ctx_end]!r}...")

# Now test with the actual configured patterns
print("\n--- Testing configured Item_1A header patterns ---")
specs = load_section_specs()
item_1a = next(s for s in specs if s.name == "Item_1A")
print(f"Patterns: {item_1a.header_patterns}")
for pat in item_1a.header_patterns:
    matches = list(re.finditer(pat, text, re.IGNORECASE))
    print(f"  Pattern {pat!r}: {len(matches)} matches")
    for m in matches[:3]:
        ctx_start = max(0, m.start() - 30)
        ctx_end = min(len(text), m.end() + 80)
        print(f"    @ pos {m.start()}: ...{text[ctx_start:ctx_end]!r}...")