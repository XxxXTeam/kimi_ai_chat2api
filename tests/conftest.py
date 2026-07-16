import pytest

from kimi_gateway.config import Settings


@pytest.fixture
def test_settings():
    return Settings(_env_file=None, api_keys=("real-test-key",), upstream_refresh_seconds=900)


@pytest.fixture
def page_html():
    return '''<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"test-nonce","maxLength":"4000","maxConversation":"30"};</script>'''