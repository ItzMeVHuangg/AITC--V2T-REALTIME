"""Adding terms for a meeting from the control page: AI suggestions, review, writing the glossary files."""

import asyncio
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from v2t.glossary import load_glossary, load_keyterms
from v2t.server import create_app, decode_image
from v2t.terms_import import add_terms, clean_field, extract_terms, normalise_result

PIN = "246810"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
GLOSSARY = """# comment line
en,vi
seizure semiology|semiology,triệu chứng học cơn động kinh
SEEG|stereo-EEG,SEEG|điện não đồ định vị lập thể
"""
KEYTERMS = """# Extra English terms
# one per line
Olivier Aron
"""


@pytest.fixture
def files(tmp_path):
    g, k = tmp_path / "glossary.csv", tmp_path / "keyterms.txt"
    g.write_text(GLOSSARY, encoding="utf-8")
    k.write_text(KEYTERMS, encoding="utf-8")
    return g, k


def test_clean_field_keeps_one_safe_line():
    assert clean_field("  focal\ncortical  dysplasia ,") == "focal cortical dysplasia"
    assert clean_field("SEEG | điện não đồ định vị lập thể") == "SEEG|điện não đồ định vị lập thể"
    assert len(clean_field("x" * 500)) == 120


def test_normalise_marks_terms_already_in_the_glossary(files):
    g, k = files
    data = {"terms": [{"en": "Seizure semiology", "vi": "triệu chứng học cơn"},
                      {"en": "focal cortical dysplasia|FCD", "vi": "loạn sản vỏ não khu trú"},
                      {"en": "focal cortical dysplasia", "vi": "trùng lặp"},
                      {"en": "", "vi": "thiếu tiếng Anh"}, "not a dict"],
            "names": ["Olivier Aron", "Cleveland Clinic", "Cleveland Clinic"], "source_text": "OFFICIAL PROGRAM"}
    out = normalise_result(data, g, k)
    assert [(t["en"], t["exists"]) for t in out["terms"]] == [("Seizure semiology", True),
                                                               ("focal cortical dysplasia|FCD", False)]
    assert out["names"] == [{"name": "Olivier Aron", "exists": True}, {"name": "Cleveland Clinic", "exists": False}]
    assert out["source_text"] == "OFFICIAL PROGRAM"


def test_add_terms_puts_new_rows_first_and_skips_known_ones(files):
    g, k = files
    result = add_terms(g, k, [{"en": "focal cortical dysplasia|FCD", "vi": "loạn sản vỏ não khu trú"},
                              {"en": "laser ablation, MR-guided", "vi": "đốt laser dưới hướng dẫn cộng hưởng từ"},
                              {"en": "SEEG", "vi": "đã có"}],
                       ["Medtronic", "olivier aron"], source="ảnh chương trình")
    assert result == {"added": 2, "names_added": 1, "skipped": 1}
    terms = load_glossary(g)
    assert [t.main_en for t in terms][:2] == ["focal cortical dysplasia", "laser ablation, MR-guided"]  # comma quoted
    assert terms[0].en == ("focal cortical dysplasia", "FCD")
    assert len(terms) == 4
    assert "# Thêm từ trang điều khiển" in g.read_text(encoding="utf-8")
    # New names come before the old extra terms, so they are boosted first.
    assert load_keyterms(k, [], "en")[:2] == ["Medtronic", "Olivier Aron"]


def test_add_terms_creates_missing_files(tmp_path):
    g, k = tmp_path / "new" / "glossary.csv", tmp_path / "new" / "keyterms.txt"
    assert add_terms(g, k, [{"en": "hemispherotomy", "vi": "cắt rời bán cầu"}], ["Montreal Children's Hospital"]) == \
        {"added": 1, "names_added": 1, "skipped": 0}
    assert load_glossary(g)[0].main_vi == "cắt rời bán cầu"


class FakeLLM:
    model = "fake-vision"
    cost_usd = 0.0012

    def __init__(self, settings=None):
        self.calls = []

    async def json(self, system, user, max_tokens=4000, images=None):
        self.calls.append((user, images))
        if "fail" in user:
            raise RuntimeError("OpenAI 401: bad key")
        return {"terms": [{"en": "cortical stimulation", "vi": "kích thích vỏ não"},
                          {"en": "SEEG", "vi": "SEEG"}],
                "names": ["Teeradej Srikijvilaikul"], "source_text": "read from image" if images else ""}


def test_extract_terms_needs_some_input():
    with pytest.raises(ValueError):
        asyncio.run(extract_terms(FakeLLM(), "  ", []))
    llm = FakeLLM()
    asyncio.run(extract_terms(llm, "Epilepsy surgery symposium", [(PNG, "image/png")]))
    user, images = llm.calls[0]
    assert "Epilepsy surgery symposium" in user and images == [(PNG, "image/png")]


def test_decode_image_accepts_only_images():
    url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert decode_image(url) == (PNG, "image/png")
    for bad in ("data:text/html;base64,PGI+", "data:image/png;base64,***", "image/png;base64,AAAA", "hello"):
        with pytest.raises(ValueError):
            decode_image(bad)


class FakeSettings:
    def __init__(self, tmp: Path, g: Path, k: Path):
        self.transcripts_dir, self.glossary_path, self.keyterms_path = tmp, g, k


class FakePipeline:
    def __init__(self, settings):
        self.settings, self.reloads, self.paused, self.mode = settings, 0, False, "en-vi"

    async def start(self):
        pass

    async def stop(self):
        pass

    async def reload_terms(self):
        self.reloads += 1
        return {"glossary": len(load_glossary(self.settings.glossary_path)), "keyterms": 3}

    def status(self):
        return {}


def _client(tmp_path, files):
    holder = {}

    def factory(hub):
        holder["p"] = FakePipeline(FakeSettings(tmp_path, *files))
        return holder["p"]

    app = create_app(factory, 8000, control_pin=PIN, allowed_origins=[], public_url="https://x.test/")
    return TestClient(app), holder


def test_terms_api_needs_the_pin(tmp_path, files):
    c, _ = _client(tmp_path, files)
    with c:
        assert c.get("/api/terms").status_code == 401
        assert c.post("/api/terms/extract", json={"text": "x"}).status_code == 401
        assert c.post("/api/terms/add", json={"terms": []}).status_code == 401


def test_extract_review_add_flow(tmp_path, files, monkeypatch):
    import v2t.server as server_mod

    monkeypatch.setattr(server_mod, "LLM", FakeLLM)
    c, holder = _client(tmp_path, files)
    h = {"X-Control-Pin": PIN}
    with c:
        assert c.get("/api/terms", headers=h).json()["count"] == 2
        img = "data:image/png;base64," + base64.b64encode(PNG).decode()
        r = c.post("/api/terms/extract", headers=h, json={"text": "SEEG symposium", "images": [img]})
        assert r.status_code == 200, r.text
        d = r.json()
        assert [(t["en"], t["exists"]) for t in d["terms"]] == [("cortical stimulation", False), ("SEEG", True)]
        assert d["source_text"] == "read from image" and d["model"] == "fake-vision"
        # Nothing saved yet.
        assert c.get("/api/terms", headers=h).json()["count"] == 2
        r = c.post("/api/terms/add", headers=h, json={"terms": [{"en": "cortical stimulation", "vi": "kích thích vỏ não"}],
                                                       "names": ["Teeradej Srikijvilaikul"], "source": "ảnh"})
        assert r.json() == {"added": 1, "names_added": 1, "skipped": 0, "glossary": 3, "keyterms": 3}
        assert holder["p"].reloads == 1
        assert c.get("/api/terms", headers=h).json()["rows"][0] == {"en": "cortical stimulation", "vi": "kích thích vỏ não"}
        csv_text = c.get("/api/terms/export", headers=h).text
        assert csv_text.startswith("﻿") and "cortical stimulation" in csv_text


def test_extract_errors_are_shown(tmp_path, files, monkeypatch):
    import v2t.server as server_mod

    monkeypatch.setattr(server_mod, "LLM", FakeLLM)
    c, _ = _client(tmp_path, files)
    h = {"X-Control-Pin": PIN}
    with c:
        assert c.post("/api/terms/extract", headers=h, json={"text": " "}).status_code == 400
        assert c.post("/api/terms/extract", headers=h, json={"images": ["data:text/html;base64,PGI+"]}).status_code == 400
        r = c.post("/api/terms/extract", headers=h, json={"text": "please fail"})
        assert r.status_code == 502 and "bad key" in r.json()["detail"]
