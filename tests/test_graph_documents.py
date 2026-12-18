"""Format, permission and negative-extraction regression checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from empath.graphrag.documents import extract, ingest_documents, process_documents
from empath.graphrag.graph import extract_graph


class GraphDocumentsTest(unittest.TestCase):
    def test_formats(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix, text in {"txt":"Check receipt.", "md":"## Check receipt.",
                                 "csv":"step\nCheck receipt.", "json":'[{"step":"Check receipt."}]',
                                 "html":"<nav>ignore</nav><p>Check receipt.</p>"}.items():
                file = root/("guide."+suffix)
                file.write_text(text)
                self.assertIn("Check receipt.",extract(file))
            file = root/"guide.docx"
            word = Document()
            word.add_paragraph("Check receipt.")
            word.save(file)
            self.assertIn("Check receipt.",extract(file))
            pdf = PdfWriter()
            page = pdf.add_blank_page(300,300)
            font = DictionaryObject({NameObject("/Type"):NameObject("/Font"),
                                     NameObject("/Subtype"):NameObject("/Type1"),
                                     NameObject("/BaseFont"):NameObject("/Helvetica")})
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"):pdf._add_object(font)})})
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 10 100 Td (Check receipt.) Tj ET")
            page[NameObject("/Contents")] = pdf._add_object(stream)
            file = root/"guide.pdf"
            pdf.write(file)
            self.assertIn("Check receipt.",extract(file))

    def test_unsupported_relation(self):
        chunks = process_documents(ingest_documents())
        c = next(c for c in chunks if c["ref"]=="order-policy#1")
        lexicon = {"Payment discrepancy":["CustomerIssue"],"order status policy":["Policy"]}
        for text in ["Payment discrepancy is not subject to order status policy.",
                     "What if Payment discrepancy is subject to order status policy?"]:
            _, edges = extract_graph([{**c,"passage":text}],lexicon)
            self.assertFalse(any(e["rel"]=="ISSUE_RELATES_TO_POLICY" for e in edges))
