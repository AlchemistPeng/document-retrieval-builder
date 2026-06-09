from app.models.block import RawBlock
from app.structure.heading_detector import HeadingDetector


def test_heading_detector_numbered_and_font_size():
    detector = HeadingDetector()
    numbered = RawBlock(block_id="b1", document_id="doc", order=0, text="1.2 System Design", block_type="paragraph")
    assert detector.detect_heading_level(numbered) == 2

    body = RawBlock(block_id="b2", document_id="doc", order=1, text="normal body", block_type="paragraph", font_size=10)
    title = RawBlock(block_id="b3", document_id="doc", order=2, text="Large Title", block_type="paragraph", font_size=16)
    detected = detector.detect_headings([body, title])
    assert detected[1].block_type == "heading"
    assert detected[1].heading_level == 1
