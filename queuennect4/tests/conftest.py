import pytest

from mcnn_queuennect4.bots import build_search, search_binary


@pytest.fixture(scope="session", autouse=True)
def rust_executable():
    if not search_binary().exists():
        build_search()
