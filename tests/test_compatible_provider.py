import json
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from churn_cli import config, providers
from churn_cli.main import cli


@pytest.fixture
def compatible(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setenv("CHURN_COMPATIBLE_BASE_URL", "http://localhost:8000/team/v1/")
    monkeypatch.setenv("CHURN_COMPATIBLE_MODEL", "local/test")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.delenv("COMPATIBLE_API_KEY", raising=False)
    return providers.get_provider("compatible")


def test_local_chat_without_cloud_login(compatible):
    with patch("http.client.HTTPConnection") as connect:
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"choices":[{"message":{"content":"answer"}}]}'
        assert compatible.call_model("question") == "answer"
        request = connect.return_value.request
        request.assert_called_once()
        assert request.call_args.args == ("POST", "/team/v1/chat/completions")
        assert "Authorization" not in request.call_args.kwargs["headers"]
        assert json.loads(request.call_args.kwargs["body"]) == {
            "model": "local/test",
            "messages": [{"role": "user", "content": "question"}],
        }


@pytest.mark.parametrize("url", ["", "bad", "http://remote.example/v1", "https://host/v1?key=x"])
def test_invalid_root_stops_before_request(compatible, monkeypatch, url, capsys):
    monkeypatch.setenv("CHURN_COMPATIBLE_BASE_URL", url)
    with patch("http.client.HTTPConnection") as http, patch("http.client.HTTPSConnection") as https:
        assert compatible.call_model("test") is None
        http.assert_not_called()
        https.assert_not_called()
    assert "CHURN_COMPATIBLE_BASE_URL" in capsys.readouterr().out


def test_missing_model(compatible, monkeypatch, capsys):
    monkeypatch.delenv("CHURN_COMPATIBLE_MODEL")
    assert compatible.call_model("test") is None
    assert "CHURN_COMPATIBLE_MODEL" in capsys.readouterr().out


def test_error_does_not_echo_credentials_or_retry(compatible, monkeypatch, capsys):
    marker = "sensitive-value"
    monkeypatch.setenv("COMPATIBLE_API_KEY", marker)
    with patch("http.client.HTTPConnection") as connect:
        request = connect.return_value.request
        request.side_effect = TimeoutError(marker)
        assert compatible.call_model("test") is None
        request.assert_called_once()
        assert request.call_args.kwargs["headers"]["Authorization"] == f"Bearer {marker}"
    output = capsys.readouterr().out
    assert "endpoint" in output and marker not in output
    runner = CliRunner()
    assert runner.invoke(cli, ["config", "provider", "compatible"]).exit_code == 0
    for args in (["auth", "status"], ["config", "show"]):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0 and marker not in result.output


@pytest.mark.parametrize("status, body", [(404, b"private"), (200, b"private"), (200, b'{"choices":[]}')])
def test_bad_response_is_not_a_document(compatible, capsys, status, body):
    with patch("http.client.HTTPConnection") as connect:
        response = connect.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = body
        assert compatible.call_model("test") is None
        connect.return_value.request.assert_called_once()
        connect.return_value.close.assert_called_once()
    output = capsys.readouterr().out
    assert "private" not in output
    assert ("404" if status == 404 else "message content") in output
