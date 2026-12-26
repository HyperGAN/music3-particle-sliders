"""Prompt and adapter metadata validation is independent of rights hints."""
import pytest

from music3.native import sound_only


@pytest.mark.parametrize("text", [
    "a ballad in the style of a famous singer",
    "inspired by spring rain",
    "wind that sounds like waves",
    "verse — meaning changes",
    "close breathy vocal, small dry room, fingerpicked steel strings",
])
def test_reference_phrases_are_preserved(text):
    assert sound_only(text) == text


def test_prompt_text_still_requires_a_string():
    with pytest.raises(ValueError, match="string"):
        sound_only(None)
