import unittest

from rag_app.parsers import parse_document_text, supported_suffixes


class ParsersTest(unittest.TestCase):
    def test_supported_suffixes_include_html(self):
        self.assertIn(".html", supported_suffixes())
        self.assertIn(".htm", supported_suffixes())

    def test_parse_plain_text_returns_stripped_text(self):
        self.assertEqual(parse_document_text(".txt", "  hello rag  "), "hello rag")

    def test_parse_html_removes_scripts_styles_and_tags(self):
        html = """
        <html>
          <head><style>.x{color:red}</style><script>alert(1)</script></head>
          <body><h1>RAG Guide</h1><p>Retrieval augmented generation.</p></body>
        </html>
        """

        text = parse_document_text(".html", html)

        self.assertIn("RAG Guide", text)
        self.assertIn("Retrieval augmented generation.", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("color:red", text)


if __name__ == "__main__":
    unittest.main()
