import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import io

from app import app


def test_upload_rejects_missing_file():
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_id"] = 1
        sess["username"] = "testuser"

    response = client.post("/upload", data={}, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"No file was received" in response.data


def test_upload_rejects_non_csv_file():
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_id"] = 1
        sess["username"] = "testuser"

    data = {
        "file": (io.BytesIO(b"not a csv"), "bad.txt")
    }

    response = client.post("/upload", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"Invalid file type" in response.data


def test_custom_months_reject_same_month():
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_id"] = 1
        sess["username"] = "testuser"

    response = client.post(
        "/dashboard/fake1234/custom-months",
        data={
            "baseline_month": "2010-01",
            "current_month": "2010-01"
        }
    )

    assert response.status_code == 200
    assert b"must be different" in response.data or b"cannot be the same" in response.data