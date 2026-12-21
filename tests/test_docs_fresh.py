from pathlib import Path

import pytest

from licmlops import docs

pytestmark = pytest.mark.skipif(not Path("results/loadtest_stats.csv").exists(), reason="run make train drift loadtest")


def test_readme_table_and_model_card_match_results():
    m, d, lt = docs.load()
    readme = Path("README.md").read_text()
    block = readme[readme.index(docs.START) + len(docs.START) : readme.index(docs.END)]
    assert block == docs.table(m, d, lt)
    assert Path("MODEL_CARD.md").read_text() == docs.model_card(m, d, lt)
    assert Path("docs/RESUME_BULLETS.md").read_text() == docs.bullets(m, d, lt)
