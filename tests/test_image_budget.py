"""Picture sizing for a token budget, shared by the runtimes."""

from __future__ import annotations

import pytest

from evsearch.engine_common import DEFAULT_IMAGE_SOFT_TOKENS, VALID_SOFT_TOKENS, vision_image_size


def test_default_budget():
    assert DEFAULT_IMAGE_SOFT_TOKENS == 140


@pytest.mark.parametrize("budget", VALID_SOFT_TOKENS)
@pytest.mark.parametrize("hw", [(375, 500), (500, 375), (256, 256), (3000, 4000), (40, 2000), (2000, 40)])
def test_vision_image_size_fits_budget(budget, hw):
    h, w = vision_image_size(*hw, budget)
    assert h % 48 == 0 and w % 48 == 0
    assert (h // 48) * (w // 48) <= budget


def test_vision_image_size_known_values():
    # Same numbers transformers' get_aspect_ratio_preserving_size gives.
    assert vision_image_size(375, 500, 280) == (672, 912)
    assert vision_image_size(375, 500, 140) == (480, 624)
    assert vision_image_size(375, 500, 70) == (336, 432)
    assert vision_image_size(40, 2000, 70) == (48, 2832)


def test_vision_image_size_matches_transformers():
    mod = pytest.importorskip("transformers.models.gemma4.image_processing_gemma4")
    for hw in [(375, 500), (1080, 1920), (300, 7000), (999, 1001)]:
        for budget in VALID_SOFT_TOKENS:
            assert vision_image_size(*hw, budget) == mod.get_aspect_ratio_preserving_size(*hw, 16, budget * 9, 3)
