import pytest

from kimi_gateway.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    """Clear the settings cache before and after each test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def test_settings():
    return Settings(_env_file=None, api_keys=("real-test-key",), upstream_refresh_seconds=900)


@pytest.fixture
def page_html():
    return '''<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"test-nonce","maxLength":"4000","maxConversation":"30"};</script>'''
