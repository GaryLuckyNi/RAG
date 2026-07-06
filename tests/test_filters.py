import unittest

from rag_app.filters import build_metadata_filter, filter_config


class FiltersTest(unittest.TestCase):
    def test_filter_config_defaults_to_public_visibility(self):
        config = filter_config({})

        self.assertEqual(config.visibility, "public")
        self.assertIsNone(config.doc_type)

    def test_filter_config_reads_environment_values(self):
        config = filter_config(
            {
                "RAG_VISIBILITY": "internal",
                "RAG_DOC_TYPE": "policy",
                "RAG_PART_TYPE": "table",
                "RAG_SOURCE_TYPE": "pdf",
                "RAG_AUTHORITY_LEVEL": "official",
                "RAG_EXPIRED": "false",
                "RAG_EFFECTIVE_DATE_FROM": "2026-01-01",
                "RAG_EFFECTIVE_DATE_TO": "2026-12-31",
            }
        )

        self.assertEqual(config.visibility, "internal")
        self.assertEqual(config.doc_type, "policy")
        self.assertEqual(config.part_type, "table")
        self.assertEqual(config.source_type, "pdf")
        self.assertEqual(config.authority_level, "official")
        self.assertEqual(config.expired, "false")
        self.assertEqual(config.effective_date_from, "2026-01-01")
        self.assertEqual(config.effective_date_to, "2026-12-31")

    def test_build_metadata_filter_uses_and_for_multiple_fields(self):
        config = filter_config({"RAG_VISIBILITY": "public", "RAG_DOC_TYPE": "guide"})

        self.assertEqual(
            build_metadata_filter(config),
            {"$and": [{"visibility": "public"}, {"doc_type": "guide"}]},
        )

    def test_build_metadata_filter_returns_single_field_without_and(self):
        config = filter_config({"RAG_VISIBILITY": "public"})

        self.assertEqual(build_metadata_filter(config), {"visibility": "public"})

    def test_build_metadata_filter_supports_extended_fields(self):
        config = filter_config(
            {
                "RAG_VISIBILITY": "",
                "RAG_PART_TYPE": "code",
                "RAG_SOURCE_TYPE": "markdown",
                "RAG_AUTHORITY_LEVEL": "official",
                "RAG_EXPIRED": "false",
                "RAG_EFFECTIVE_DATE_FROM": "2026-01-01",
                "RAG_EFFECTIVE_DATE_TO": "2026-12-31",
            }
        )

        self.assertEqual(
            build_metadata_filter(config),
            {
                "$and": [
                    {"part_type": "code"},
                    {"source_type": "markdown"},
                    {"authority_level": "official"},
                    {"expired": "false"},
                    {"effective_date": {"$gte": "2026-01-01"}},
                    {"effective_date": {"$lte": "2026-12-31"}},
                ]
            },
        )


if __name__ == "__main__":
    unittest.main()
