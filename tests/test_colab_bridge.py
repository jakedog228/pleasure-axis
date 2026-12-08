"""Token checks of tools/colab_bridge.py."""
from types import SimpleNamespace

import pytest

pytest.importorskip("websockets")
import colab_bridge as cb  # noqa: E402


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setattr(cb, "TOKEN", "s3cret-token")
    return "s3cret-token"


def req(path, auth=None):
    return SimpleNamespace(path=path, headers={"Authorization": auth} if auth else {})


def test_query_and_bearer_tokens_are_accepted(token):
    assert cb.check_token(None, req(f"/?access_token={token}")) is None
    assert cb.check_token(None, req("/", f"Bearer {token}")) is None


@pytest.mark.parametrize("path,auth", [
    ("/?access_token=s3cret-token-and-more", None),      # a longer token used to pass a substring test
    ("/?x=access_token=s3cret-token", None),             # so did the token inside another parameter
    ("/s3cret-token", None),
    ("/?access_token=", None),
    ("/", "Bearer wrong"),
    ("/", "Basic s3cret-token"),
])
def test_anything_else_is_refused(token, path, auth):
    assert cb.check_token(None, req(path, auth)) is not None


def test_same_secret():
    assert cb.same_secret("abc", "abc")
    assert not cb.same_secret("abc", "abd")
    assert not cb.same_secret(None, "abc") and not cb.same_secret("", "") and not cb.same_secret("abc", None)
