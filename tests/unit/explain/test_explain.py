from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from upig.config import Settings
from upig.demo.chat_app import ChatService, create_app
from upig.explain import ExplainRequest, Explainer
from upig.explain.pipeline import ELSEWHERE, USER_SOURCES, check_translation, is_vietnamese, sentences
from upig.llm.ollama import ChatResult, OllamaError
from upig.rag.store import Hit

DOCS = {
    "owasp:auth#1": {
        "chunk_id": "owasp:auth#1", "doc_id": "owasp:auth", "source": "owasp",
        "title": "OWASP Authentication Cheat Sheet", "section": "Transmit Passwords Only Over TLS",
        "source_url": "https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html",
        "text": "Transmit Passwords Only Over TLS\n"
                "The login page must be served over TLS so that the login form posts credentials safely. Short.",
    },
    "owasp:csrf#1": {
        "chunk_id": "owasp:csrf#1", "doc_id": "owasp:csrf", "source": "owasp",
        "title": "OWASP Cross-Site Request Forgery Prevention Cheat Sheet", "section": "Synchronizer Token Pattern",
        "source_url": "https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html",
        "text": "The CSRF token can be sent back to the server as a hidden field on a form submission.",
    },
    "capec:98#1": {
        "chunk_id": "capec:98#1", "doc_id": "capec:98", "source": "capec", "title": "CAPEC-98: Phishing",
        "section": "Description", "source_url": "https://capec.mitre.org/data/definitions/98.html",
        "text": "Phishing pages imitate a login form posts page to collect user credentials over the server.",
    },
    "ftc:invest#1": {
        "chunk_id": "ftc:invest#1", "doc_id": "ftc:invest", "source": "ftc", "title": "Investment Scams",
        "section": "Signs", "source_url": "https://consumer.ftc.gov/articles/investment-scams",
        "text": "Only scammers promise big guaranteed profits from an investment.",
    },
    "ftc:login#1": {
        "chunk_id": "ftc:login#1", "doc_id": "ftc:login", "source": "ftc", "title": "Phishing Scams",
        "section": "", "source_url": "https://consumer.ftc.gov/articles/phishing",
        "text": "A fake page may ask for your password.",
    },
    "vn:gift#1": {
        "chunk_id": "vn:gift#1", "doc_id": "vn:gift", "source": "vn_guides", "title": "Cẩm nang", "section": "Quà tặng",
        "source_url": "https://bank.example.vn/cam-nang.pdf",
        "text": "Không nộp phí để nhận quà tặng hoặc tiền trúng thưởng từ người lạ.",
    },
}
VI = {
    "The login page must be served over TLS so that the login form posts credentials safely.":
        "Trang đăng nhập phải được phục vụ qua TLS để biểu mẫu đăng nhập gửi thông tin đăng nhập một cách an toàn.",
    "The CSRF token can be sent back to the server as a hidden field on a form submission.":
        "Mã CSRF có thể được gửi lại máy chủ dưới dạng một trường ẩn khi gửi biểu mẫu.",
    "Only scammers promise big guaranteed profits from an investment.":
        "Chỉ kẻ lừa đảo mới hứa chắc chắn có lợi nhuận lớn khi đầu tư.",
    "Phishing pages imitate a login form posts page to collect user credentials over the server.":
        "Trang lừa đảo bắt chước biểu mẫu đăng nhập để thu thập thông tin đăng nhập của người dùng qua máy chủ.",
}
WORD = re.compile(r"\w+")


def words(s: str) -> set[str]:
    return set(WORD.findall(s.lower()))


class FakeEncoder:
    def encode(self, texts, **kw):
        return [SimpleNamespace(dense=t, sparse=t) for t in texts]


class FakeStore:
    """Scores documents by shared words; honours the source filter like Qdrant would."""

    def __init__(self):
        self.filters = []

    def _search(self, query, limit, query_filter):
        allowed = set(query_filter.must[0].match.any)
        self.filters.append(allowed)
        hits = [(len(words(query) & words(p["text"])), cid, p) for cid, p in DOCS.items() if p["source"] in allowed]
        hits = sorted((h for h in hits if h[0]), key=lambda h: -h[0])[:limit]
        return [Hit(cid, min(0.99, 0.5 + 0.05 * n), i + 1, p) for i, (n, cid, p) in enumerate(hits)]

    def search_dense(self, vector, limit=10, query_filter=None):
        return self._search(vector, limit, query_filter)

    def search_sparse(self, weights, limit=10, query_filter=None):
        return self._search(weights, limit, query_filter)


class FakeReranker:
    """Share of query words found in the passage; a translation from VI matches its sentence."""

    def score(self, query, passages):
        out = []
        for p in passages:
            if VI.get(p) == query:
                out.append(0.97)
            else:
                q = words(query)
                out.append(len(q & words(p)) / max(1, len(q)))
        return out


class FakeLLM:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        if self.mode == "down":
            raise OllamaError("Ollama is not reachable")
        out = {}
        for cid, quote in re.findall(r'^([A-Z]\d+): "(.*)"$', messages[1]["content"], flags=re.M):
            out[cid] = {"vi": "应用程序应该以通用方式响应" if self.mode == "chinese" else VI[quote]}
        return ChatResult(json.dumps(out, ensure_ascii=False), "qwen2.5:3b-instruct", 236, 153, 1.0, 0.0, 150.0)


INVEST = {"id": "S1", "query": "scammers promise big guaranteed profits from an investment"}
LOGIN = {"id": "S2", "query": "phishing pages imitate a login form to collect user credentials"}
NOTHING = {"id": "S3", "query": "biometric fingerprint enrollment ceremony"}
GIFT = {"id": "A1", "query": "không nộp phí để nhận quà tặng hoặc tiền trúng thưởng"}


def request(*items, **kw) -> ExplainRequest:
    return ExplainRequest.model_validate({"items": list(items or (INVEST, LOGIN, NOTHING)), **kw})


def explainer(llm=None, store=None):
    llm = llm or FakeLLM()
    return Explainer(FakeEncoder(), store or FakeStore(), FakeReranker(), lambda m: llm, Settings())


def test_one_translated_sentence_per_question_public_advice_first():
    store = FakeStore()
    out = explainer(store=store).explain(request())
    assert out["schema_version"] == "upig-rag-explanation-v2" and out["case_id"] == ""
    items = {i["id"]: i for i in out["items"]}
    assert items["S1"]["source"] == "ftc" and items["S1"]["vi"].startswith("Chỉ kẻ lừa đảo")
    assert items["S1"]["quote"].startswith("Only scammers") and items["S1"]["url"].startswith("https://consumer.ftc.gov")
    # the public page on logins does not answer this question, so the technical documents are used
    assert items["S2"]["source"] == "capec" and items["S2"]["vi"].startswith("Trang lừa đảo")
    assert "S3" not in items and out["checks"][2] == {"id": "S3", "result": "không có câu trích đủ liên quan"}
    assert out["generator"] == "qwen2.5:3b-instruct"
    public = {"ftc", "cftc", "cisa", "vn_guides", "esma"}
    assert store.filters[:3] == [public, public, public] and {"owasp", "nist", "mitre_attack", "capec"} in store.filters


def test_vietnamese_sentences_are_quoted_without_the_llm():
    llm = FakeLLM()
    out = explainer(llm).explain(request(GIFT))
    (item,) = out["items"]
    assert item["vi"] == item["quote"] == "Không nộp phí để nhận quà tặng hoặc tiền trúng thưởng từ người lạ."
    assert llm.calls == [] and out["generator"] is None


def test_the_same_sentence_is_not_used_twice():
    out = explainer().explain(request(INVEST, {**INVEST, "id": "S2"}))
    assert [i["id"] for i in out["items"]] == ["S1"]


def test_bad_translation_and_llm_down_keep_the_original_quote():
    out = explainer(FakeLLM("chinese")).explain(request(INVEST))
    assert out["items"][0]["vi"] is None and out["items"][0]["quote"].startswith("Only scammers")
    assert out["checks"][0]["result"] == "không phải tiếng Việt" and out["generator"] is None
    out = explainer(FakeLLM("down")).explain(request(INVEST))
    assert out["status"] == "OK" and out["items"][0]["vi"] is None
    assert any("Không gọi được" in n for n in out["notes"])


def test_llm_only_receives_the_quotes():
    llm = FakeLLM()
    explainer(llm).explain(request())
    (messages, kw), = llm.calls
    user = messages[1]["content"]
    assert "Only scammers" in user and LOGIN["query"] not in user and "a" * 32 not in user
    assert set(kw["format"]["required"]) == {"S1", "S2"} and kw["temperature"] == 0.0


def test_translation_checks_and_sentence_split():
    src = "The CSRF token can be sent back to the server as a hidden field on a form submission."
    good = "Mã CSRF có thể được gửi lại máy chủ dưới dạng một trường ẩn khi gửi biểu mẫu."
    assert check_translation(good, src, 0.9) is None
    assert check_translation(good, src, 0.1).startswith("không khớp")
    assert check_translation("CSRF令牌不应通过同步模式传输到cookie中", src, 0.9) == "không phải tiếng Việt"
    assert check_translation("Mã CSRF được gửi qua trường ẩn.", src, 0.9).startswith("độ dài lệch")
    assert check_translation(good + " Xem T1056.", src, 0.9) == "thêm mã ATT&CK/CAPEC không có trong câu gốc"
    assert sentences("A heading with no stop\n- The user ID or password was incorrect.\nToo short.") == [
        "The user ID or password was incorrect."]
    # PDF text breaks lines inside a sentence; table-of-contents lines and cut-off fragments are not quotes.
    pdf = ("MỤC LỤC\n1. Giả danh ngân hàng, ví điện tử ........................ 4\n7\n"
           "- Không cung cấp mật khẩu, mã OTP qua điện thoại, mạng xã\nhội cho bất kỳ ai.\n"
           "đảo thường yêu cầu chuyển tiền gấp trong vòng vài phút nữa.\n"
           "Liên hệ ngay với ngân hàng để khóa tài khoản và\ndừng mọi giao dịch.")
    assert sentences(pdf, pdf=True) == [
        "Không cung cấp mật khẩu, mã OTP qua điện thoại, mạng xã hội cho bất kỳ ai.",
        "Liên hệ ngay với ngân hàng để khóa tài khoản và dừng mọi giao dịch."]


def test_request_contract():
    assert is_vietnamese(VI["Only scammers promise big guaranteed profits from an investment."])
    for bad in ({"items": []}, {"items": [INVEST, INVEST]}, {"items": [{"id": "x", "query": "hidden"}]},
                {"schema_version": "upig-rag-request-v1"}):
        with pytest.raises(ValidationError):
            request(**bad) if "items" not in bad else ExplainRequest.model_validate(bad)


def test_api_explain_endpoint():
    retriever = SimpleNamespace(encoder=FakeEncoder(), store=FakeStore(), reranker=FakeReranker())
    svc = ChatService(Settings(), retriever, llm_factory=lambda m: FakeLLM(), info={"chunks": 3})
    with TestClient(create_app(lambda: svc), client=("127.0.0.1", 50000)) as c:
        body = request().model_dump()
        r = c.post("/api/explain", json=body)
        assert r.status_code == 200 and r.json()["items"][0]["id"] == "S1"
        body["items"][0]["id"] = "not an id"
        assert c.post("/api/explain", json=body).status_code == 422


def test_other_machines_need_the_shared_key():
    retriever = SimpleNamespace(encoder=FakeEncoder(), store=FakeStore(), reranker=FakeReranker())
    svc = ChatService(Settings(), retriever, llm_factory=lambda m: FakeLLM(), info={"chunks": 3})
    body = request().model_dump()
    remote = ("10.128.181.20", 50000)
    with TestClient(create_app(lambda: svc), client=remote) as c:  # no RAG_API_KEY: refused
        assert c.post("/api/explain", json=body).status_code == 403
        assert c.post("/api/ask", json={"question": "x"}).status_code == 403
    with TestClient(create_app(lambda: svc, api_key="s3cret-key"), client=remote) as c:
        assert c.post("/api/explain", json=body).status_code == 401
        assert c.post("/api/explain", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/api/explain", json=body, headers={"X-API-Key": "s3cret-key"}).status_code == 200
    with TestClient(create_app(lambda: svc, api_key="s3cret-key"), client=("127.0.0.1", 50000)) as c:
        assert c.post("/api/explain", json=body).status_code == 200  # this machine needs no key
    # Older launchers call create_app() without the key: it comes from the service's settings (.env).
    svc_key = ChatService(Settings(rag_api_key="from-env"), retriever, llm_factory=lambda m: FakeLLM(),
                          info={"chunks": 3})
    with TestClient(create_app(lambda: svc_key), client=remote) as c:
        assert c.post("/api/explain", json=body).status_code == 401
        assert c.post("/api/explain", json=body, headers={"X-API-Key": "from-env"}).status_code == 200
    assert "s3cret" not in repr(Settings(rag_api_key="s3cret-key"))


def test_each_sentence_is_scored_against_the_question_in_its_language():
    class Recorder:
        def __init__(self):
            self.calls = []

        def score(self, query, texts):
            self.calls.append((query, list(texts)))
            return [0.9 if query.startswith("Nạn nhân") else 0.1] * len(texts)

    rr = Recorder()
    rag = Explainer(FakeEncoder(), FakeStore(), rr, lambda m: FakeLLM(), Settings())
    read = ["FTC: Go to IdentityTheft.gov to report it.",
            "Cẩm nang: Liên hệ ngay lập tức với ngân hàng để báo cáo lừa đảo và dừng mọi giao dịch."]
    scores = rag._score("What to do if you paid a scammer", "Nạn nhân cần làm gì khi bị lừa đảo", read,
                        [is_vietnamese(t) for t in read])
    assert scores == [0.1, 0.9]
    assert rr.calls == [("What to do if you paid a scammer", read[:1]), ("Nạn nhân cần làm gì khi bị lừa đảo", read[1:])]


@pytest.mark.parametrize("sentence", [
    "Go to IdentityTheft.gov to report it.",
    "Report the phishing attempt to the FTC at ReportFraud.ftc.gov .",
    "If you were scammed or think you saw a scam, tell the FTC right away.",
    "Search online for the name of the company or program and words like scam or complaint.",
    "Gửi cảnh báo về Trang cảnh báo an toàn thông tin Việt Nam tại địa chỉ canhbao.khonggianmang.vn.",
    "Cài đặt các công cụ bảo mật, nhận diện lừa đảo để tránh bị chiếm quyền truy cập.",
    "Visit https://example.org/check to verify the page.",
])
def test_quotes_never_send_the_reader_to_another_site(sentence):
    assert ELSEWHERE.search(sentence)


@pytest.mark.parametrize("sentence", [
    "Report it to your bank or credit union immediately.",
    "Never share your recovery phrase or private key with anyone.",
    "Không nộp phí để nhận quà tặng hoặc tiền trúng thưởng từ người lạ.",
    "Use ASP.NET Core Identity to store the password hashes.",
])
def test_ordinary_advice_is_still_quoted(sentence):
    assert not ELSEWHERE.search(sentence)


def test_the_canadian_bulletin_is_no_longer_a_source():
    assert "fcnb" not in USER_SOURCES
