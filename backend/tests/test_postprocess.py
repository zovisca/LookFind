from app.boxes import Candidate, iou, xywh_to_xyxy
from app.postprocess import clean, select, top1

W, H = 1000, 1000
ARGS = dict(accept_threshold=0.35, ambiguity_margin=0.05, ambiguity_iou=0.5)


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    assert xywh_to_xyxy([10, 20, 30, 40]) == (10, 20, 40, 60)


def test_found_single():
    s = select([Candidate((100, 100, 300, 400), 0.8)], W, H, **ARGS)
    assert s.status == "found" and s.best.score == 0.8


def test_not_found_below_threshold_keeps_guesses():
    s = select([Candidate((100, 100, 300, 400), 0.2)], W, H, **ARGS)
    assert s.status == "not_found" and s.best is None and len(s.alternatives) == 1


def test_not_found_when_empty():
    assert select([], W, H, **ARGS).status == "not_found"


def test_ambiguous_two_separate_close_scores():
    s = select([Candidate((0, 0, 200, 200), 0.70), Candidate((600, 600, 800, 800), 0.68)], W, H, **ARGS)
    assert s.status == "ambiguous" and len(s.alternatives) == 1


def test_not_ambiguous_when_gap_is_large():
    s = select([Candidate((0, 0, 200, 200), 0.80), Candidate((600, 600, 800, 800), 0.50)], W, H, **ARGS)
    assert s.status == "found"


def test_duplicates_are_merged_not_ambiguous():
    s = select([Candidate((0, 0, 200, 200), 0.70), Candidate((5, 5, 205, 205), 0.69)], W, H, **ARGS)
    assert s.status == "found" and not s.alternatives


def test_whole_image_and_tiny_boxes_dropped():
    kept = clean([Candidate((0, 0, 1000, 1000), 0.9), Candidate((0, 0, 5, 5), 0.9),
                  Candidate((100, 100, 400, 400), 0.5)], W, H)
    assert [c.score for c in kept] == [0.5]


def test_boxes_are_clipped():
    c = top1([Candidate((-50, -50, 300, 300), 0.6)], W, H)
    assert c.box == (0, 0, 300, 300)


def test_filter_contrastive_drops_boxes_matching_a_distractor():
    from app.postprocess import filter_contrastive

    cands = [Candidate((0, 0, 10, 10), 0.5, "shirt"), Candidate((20, 20, 30, 30), 0.4, "mini skirt"),
             Candidate((40, 40, 50, 50), 0.3, "skirt shirt"), Candidate((60, 60, 70, 70), 0.3, "")]
    kept = filter_contrastive(cands, ["mini", "skirt"], ["shirt", "jacket"])
    assert [c.label for c in kept] == ["mini skirt", "skirt shirt"]
    assert filter_contrastive(cands, ["belt"], []) == cands
