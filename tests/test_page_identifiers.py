from utils.overall_evaluator import eval_search


def test_versioned_report_matches_its_own_page_only():
    example = {
        "meta_info": {"file_name": "report.v2.pdf", "reference_page": [7]},
        "recall_results": [
            {"metadata": {"file_path": "pages/report.v1_7.png"}},
            {"metadata": {"file_path": "pages/report.v2_7.png"}},
        ],
    }
    metrics = eval_search([example])
    assert metrics["Recall@1"] == 0
    assert metrics["Recall@5"] == 1
    assert metrics["MRR@5"] == 0.5
