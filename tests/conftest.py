import pytest

from agent import check
from agent.context import simulated_context
from agent.data import load_store

HOT_LUNCH = simulated_context(13, 33, "clear", "Saturday")
RAINY_DINNER = simulated_context(20, 11, "rain", "Friday")
WARM_DINNER = simulated_context(20, 22, "clear", "Wednesday")


@pytest.fixture(autouse=True)
def separate_check_log(tmp_path, monkeypatch):
    """Rejected AI texts are logged to a temporary file, not to data/check_log.csv."""
    monkeypatch.setattr(check, "CHECK_LOG", tmp_path / "check_log.csv")


@pytest.fixture(scope="session")
def store():
    return load_store()


@pytest.fixture(scope="session")
def regular(store):
    """The member with the most visits."""
    return store.orders[store.orders.member_id != ""].member_id.value_counts().index[0]
