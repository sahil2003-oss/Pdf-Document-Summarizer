from pathlib import Path
from pypdf import PdfReader, PdfWriter

Path("TEST_DOCS").mkdir(exist_ok=True)
r = PdfReader("DOCUMENTS/data science practical 1.pdf")
w = PdfWriter()
for i in (31,):  # page no. 32 (we need to pass index here)
    w.add_page(r.pages[i])
w.write("TEST_DOCS/formula_test.pdf")
