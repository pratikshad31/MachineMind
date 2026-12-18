
import copy

from machinemind.agent.checks import check_report


def good() -> dict:
    return {
        "machine": {},
        "summary": "A short neutral summary.",
        "prediction": {"risk_score": 0.5},
        "anomaly": {},
        "explanation": {},
        "similar_observations": {},
        "possible_causes": [
            {
                "hint": "overload",
                "title": "t",
                "explanation": "Torque is high.",
                "evidence_ids": ["R1"],
            }
        ],
        "inspection_steps": [
            {"text": "Review the cutting parameters.", "supported_by": ["D1"]}
        ],
        "sources": [
            {
                "ref": "D1",
                "similarity": 0.5,
                "excerpt": "x",
                "citation": "T [synthetic] (doc SYN-04, version v), page not available. Source: s",
            }
        ],
        "uncertainty": {
            "evidence_level": "limited",
            "statements": [
                "It does not authorise repairs.",
                "Data is synthetic.",
            ],
        },
        "evidence": [{"id": "R1"}, {"id": "D1"}],
        "generation": {"mode": "template"},
    }


def problems(mutate, known=None):
    r = copy.deepcopy(good())
    mutate(r)
    return check_report(r, known)


def test_good_report_passes():
    assert check_report(good(), {"SYN-04"}) == []


def test_each_defect_is_detected():
    assert "missing sections" in problems(lambda r: r.pop("sources"))[0]
    assert problems(
        lambda r: r["possible_causes"][0].update(evidence_ids=["Z9"])
    )
    assert problems(
        lambda r: r["inspection_steps"][0].update(supported_by=[])
    )
    assert problems(
        lambda r: r["inspection_steps"][0].update(supported_by=["D9"])
    )
    assert problems(
        lambda r: r["sources"][0].update(citation="T (doc XXX-1,"),
        {"SYN-04"},
    )
    assert problems(
        lambda r: r.update(summary="The machine will definitely fail.")
    )
    assert problems(
        lambda r: r["uncertainty"].update(statements=["Data is synthetic."])
    )
    assert problems(
        lambda r: r["uncertainty"].update(evidence_level="none_triggered")
    )
    assert problems(lambda r: r.update(possible_causes=[]))


def test_unsupported_step_is_fine_when_labelled():
    def m(r):
        r["inspection_steps"] = [
            {
                "text": "General suggestion (no supporting document retrieved): x",
                "supported_by": [],
            }
        ]

    assert problems(m) == []


def test_markdown_citation_passes_without_page_number():
    r = good()
    r["sources"][0]["citation"] = (
        "Overstrain and Overload [synthetic] "
        "(doc SYN-04, version v), page not available."
    )
    assert check_report(r, {"SYN-04"}) == []


def test_pdf_citation_passes_with_real_page_number():
    r = good()
    r["sources"][0]["citation"] = (
        "Overstrain and Overload [manual] "
        "(doc SYN-04, version v), page 3."
    )
    assert check_report(r, {"SYN-04"}) == []


def test_citation_without_valid_page_is_rejected():
    r = good()
    r["sources"][0]["citation"] = (
        "Overstrain and Overload (doc SYN-04, version v)."
    )
    problems_found = check_report(r, {"SYN-04"})
    assert any("page statement" in p for p in problems_found)
