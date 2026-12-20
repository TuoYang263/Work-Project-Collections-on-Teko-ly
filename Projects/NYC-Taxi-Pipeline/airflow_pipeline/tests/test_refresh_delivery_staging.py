from unittest.mock import Mock

import pytest

from scripts import refresh_delivery_staging as staging
from scripts.refresh_state import RefreshStateError


def test_requires_reserved_identity(tmp_path, monkeypatch):
    validator = Mock()
    monkeypatch.setattr(staging, "validate_certified_release", validator)
    with pytest.raises(RefreshStateError, match="Expected reserved"):
        staging.verify_staged_delivery(tmp_path, b"{}", {}, {}, expected=None)
    validator.assert_not_called()


@pytest.mark.parametrize("matches", [True, False])
def test_reconstructs_identity(tmp_path, monkeypatch, matches):
    class Identity:
        @classmethod
        def from_active_pointer(cls, pointer):
            return actual

    expected = Identity()
    actual = expected if matches else Identity()
    monkeypatch.setattr(staging, "DeliveryIdentity", Identity)
    validator = Mock(return_value={"contract": 1})
    monkeypatch.setattr(staging, "validate_certified_release", validator)
    monkeypatch.setattr(staging, "_pointer", Mock(return_value={}))
    if matches:
        assert (
            staging.verify_staged_delivery(tmp_path, b"{}", {}, {}, expected=expected)
            is expected
        )
    else:
        with pytest.raises(RefreshStateError, match="identity mismatch"):
            staging.verify_staged_delivery(tmp_path, b"{}", {}, {}, expected=expected)
    validator.assert_called_once_with(tmp_path, b"{}", {}, {})
    assert not (tmp_path / "active.json").exists()
