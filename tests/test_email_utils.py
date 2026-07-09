from email.message import EmailMessage

from src.utils.email_utils import all_recipients, clean_text, extract_body


def test_clean_text_removes_control_characters():
    assert clean_text("hello\x00world") == "helloworld"


def test_clean_text_prefixes_spreadsheet_formula_values():
    assert clean_text("=2+2") == "'=2+2"
    assert clean_text("+SUM(A1:A2)") == "'+SUM(A1:A2)"


def test_clean_text_returns_empty_string_for_non_string():
    assert clean_text(None) == ""


def test_extract_body_handles_html_message():
    message = EmailMessage()
    message.set_content("<p>Hello <strong>world</strong></p>", subtype="html")

    assert extract_body(message) == "Hello world"


def test_all_recipients_extracts_unique_addresses():
    message = EmailMessage()
    message["From"] = "Sender <sender@example.com>"
    message["To"] = "A <a@example.com>, sender@example.com"
    message["Cc"] = "B <b@example.com>"

    recipients = all_recipients(message)

    assert "sender@example.com" in recipients
    assert "a@example.com" in recipients
    assert "b@example.com" in recipients
