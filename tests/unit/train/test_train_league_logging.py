import pytest

from train_league import _is_loggable_role


@pytest.mark.parametrize(
    "role_name,expected",
    [
        ("main_agent", True),
        ("main_exploiter", True),
        ("league_exploiter", True),
        ("snapshot", False),
        ("historical", False),
        ("random_role", False),
    ],
)
def test_is_loggable_role(role_name: str, expected: bool) -> None:
    assert _is_loggable_role(role_name) is expected
