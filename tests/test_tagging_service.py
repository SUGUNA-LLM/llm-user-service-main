"""
Tests for src/rag_service/application/tagging_service.py — domain tag detection.
"""
import pytest


class TestDetectTags:
    def _detect(self, text, max_tags=5):
        from src.rag_service.application.tagging_service import detect_tags
        return detect_tags(text, max_tags=max_tags)

    def test_detect_gst_tags(self, mock_settings):
        tags = self._detect("GST input tax credit under CGST Act")
        assert "GST" in tags

    def test_detect_it_tags(self, mock_settings):
        tags = self._detect("Income tax deduction under Section 80C with TDS implications")
        assert "IT" in tags

    def test_detect_compliance_tags(self, mock_settings):
        tags = self._detect("Annual compliance audit requirements under Companies Act")
        assert "Compliance" in tags

    def test_detect_multiple_tags(self, mock_settings):
        tags = self._detect("GST input tax credit and income tax TDS deduction compliance")
        assert len(tags) >= 2
        assert "GST" in tags
        assert "IT" in tags

    def test_max_tags_limit(self, mock_settings):
        tags = self._detect("GST CGST SGST income tax TDS compliance penalty audit ROC MCA", max_tags=2)
        assert len(tags) <= 2

    def test_empty_input(self, mock_settings):
        tags = self._detect("")
        assert tags == []

    def test_none_input(self, mock_settings):
        tags = self._detect(None)
        assert tags == []

    def test_no_domain_text(self, mock_settings):
        tags = self._detect("The weather is sunny today in Chennai")
        assert isinstance(tags, list)


class TestTagResponse:
    def test_combines_response_and_query(self, mock_settings):
        from src.rag_service.application.tagging_service import tag_response
        tags = tag_response(
            response_text="The GST rate for restaurants is 5%",
            query_text="What is GST rate?"
        )
        assert "GST" in tags

    def test_query_only(self, mock_settings):
        from src.rag_service.application.tagging_service import tag_response
        tags = tag_response(response_text="", query_text="TDS on salary under section 192")
        assert "IT" in tags


class TestTaggingBenchmark:
    """Benchmark: tagging precision and recall."""

    CASES = [
        ("GST registration process", ["GST"]),
        ("Income tax return filing", ["IT"]),
        ("TDS on rent payment", ["IT"]),
        ("CGST SGST IGST rates", ["GST"]),
        ("Annual compliance for LLP under Companies Act", ["Compliance"]),
        ("Section 80C deduction for PPF ELSS", ["IT"]),
        ("GST audit requirements", ["GST", "Compliance"]),
        ("Capital gains tax on property", ["IT"]),
        ("E-way bill for goods transport GST", ["GST"]),
        ("PF ESI labour compliance", ["ETC"]),
    ]

    def test_tagging_benchmark(self, mock_settings):
        from src.rag_service.application.tagging_service import detect_tags

        total = len(self.CASES)
        correct = 0

        for text, expected_tags in self.CASES:
            actual = detect_tags(text)
            # Check if at least one expected tag was found
            if any(t in actual for t in expected_tags):
                correct += 1

        accuracy = (correct / total) * 100

        print(f"\n{'='*60}")
        print(f"  TAGGING SERVICE BENCHMARK")
        print(f"{'='*60}")
        print(f"  Queries tested:  {total}")
        print(f"  Correct tags:    {correct}/{total} ({accuracy:.0f}%)")
        print(f"{'='*60}")

        assert correct >= total * 0.5, f"Tagging accuracy too low: {accuracy:.0f}%"
