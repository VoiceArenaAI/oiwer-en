from pathlib import Path

import pytest

from oiwer_en import prompt_template

DOCS = Path(__file__).resolve().parents[1] / "docs" / "prompts"


@pytest.mark.parametrize(("profile", "name"), [("en-US", "j20-en-US.txt"), ("en-IN", "j20.in4-en-IN.txt")])
def test_prompt_files_match_the_code(profile, name):
    path = DOCS / name
    if not path.exists():  # an installed package without the docs folder
        pytest.skip("docs/prompts not available")
    assert path.read_text(encoding="utf-8").rstrip("\n") == prompt_template(profile)


@pytest.mark.parametrize("stage", ["base", "add", "verify"])
def test_verified_prompt_files_match_the_code(stage):
    from oiwer_en.verified import prompt_templates

    path = DOCS / f"v1-{stage}-en-US.txt"
    if not path.exists():
        pytest.skip("docs/prompts not available")
    assert path.read_text(encoding="utf-8").rstrip("\n") == prompt_templates("en-US")[stage]
