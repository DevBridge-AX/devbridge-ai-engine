"""
app/core/rag/tokenizer.py 유닛 테스트.
"""

import logging

import pytest

from app.config import get_settings
from app.core.rag import tokenizer as tokenizer_module
from app.core.rag.tokenizer import (
    TOKENIZERS,
    get_tokenizer,
    tokenize_bigram_all,
    tokenize_for_bm25,
    tokenize_josa_strip,
    tokenize_kiwi,
)


class TestTokenizeForBM25:

    def test_korean_text(self):
        tokens = tokenize_for_bm25("인증 흐름이 어떻게 되나요")
        assert "인증" in tokens
        assert "어떻게" in tokens
        assert "되나요" in tokens

    def test_english_lowercase(self):
        tokens = tokenize_for_bm25("FastAPI Authentication")
        assert "fastapi" in tokens
        assert "authentication" in tokens

    def test_mixed_korean_english(self):
        tokens = tokenize_for_bm25("FastAPI 인증 설정 방법")
        assert "fastapi" in tokens
        assert "인증" in tokens
        assert "설정" in tokens

    def test_korean_bigram_expansion(self):
        tokens = tokenize_for_bm25("데이터베이스")
        assert "데이터베이스" in tokens
        assert "데이" in tokens
        assert "이터" in tokens
        assert "터베" in tokens

    def test_short_korean_no_bigram(self):
        tokens = tokenize_for_bm25("인증")
        assert "인증" in tokens
        bigrams = [t for t in tokens if len(t) == 2 and t != "인증"]
        assert len(bigrams) == 0

    def test_three_char_korean_no_bigram(self):
        tokens = tokenize_for_bm25("데이터")
        assert "데이터" in tokens
        assert "데이" not in tokens

    def test_punctuation_removed(self):
        tokens = tokenize_for_bm25("hello, world! 안녕하세요.")
        assert "," not in tokens
        assert "!" not in tokens
        assert "." not in tokens
        assert "hello" in tokens
        assert "world" in tokens

    def test_empty_text(self):
        assert tokenize_for_bm25("") == []

    def test_whitespace_only(self):
        assert tokenize_for_bm25("   \n\t  ") == []

    def test_code_tokens(self):
        tokens = tokenize_for_bm25("def main(): return user_id")
        assert "def" in tokens
        assert "main" in tokens
        assert "return" in tokens
        assert "user_id" in tokens

    def test_numbers(self):
        tokens = tokenize_for_bm25("version 3.11 port 8080")
        assert "version" in tokens
        assert "3" in tokens
        assert "11" in tokens
        assert "8080" in tokens

    def test_special_chars_only(self):
        assert tokenize_for_bm25("!@#$%^&*()") == []

    def test_mixed_korean_english_compound(self):
        tokens = tokenize_for_bm25("JWT인증토큰 검증 로직")
        assert "jwt" in tokens or "JWT" in tokens
        assert "검증" in tokens


class TestBigramAll:

    def test_two_char_token_adds_nothing(self):
        assert tokenize_bigram_all("센터") == ["센터"]

    def test_three_char_token_gets_bigrams(self):
        assert tokenize_bigram_all("데이터") == ["데이터", "데이", "이터"]
        assert tokenize_for_bm25("데이터") == ["데이터"]

    def test_four_char_token_same_as_current(self):
        assert tokenize_bigram_all("데이터베이스") == tokenize_for_bm25("데이터베이스")
        assert tokenize_bigram_all("인증흐름") == tokenize_for_bm25("인증흐름")

    def test_ascii_unchanged(self):
        assert tokenize_bigram_all("FastAPI retry_x 30") == ["fastapi", "retry_x", "30"]


class TestJosaStrip:

    def test_strips_josa(self):
        assert "센터" in tokenize_josa_strip("센터의")
        assert "주기" in tokenize_josa_strip("주기는")
        assert "정산" in tokenize_josa_strip("정산에서는")

    def test_short_stem_not_added(self):
        assert tokenize_josa_strip("회의") == ["회의"]

    def test_original_token_kept(self):
        for word in ("센터의", "주기는", "정산에서는", "회의"):
            assert word in tokenize_josa_strip(word)

    def test_longest_suffix_first_and_stem_added_once(self):
        tokens = tokenize_josa_strip("정산에서는")
        assert tokens.count("정산") == 2  # 5자 토큰의 bigram 1개 + 어간 1개
        assert tokenize_josa_strip("센터에서") == tokenize_for_bm25("센터에서") + ["센터"]

    def test_long_stem_gets_bigrams(self):
        tokens = tokenize_josa_strip("데이터베이스는")
        assert "데이터베이스" in tokens
        assert "베이" in tokens and "이스" in tokens

    def test_ascii_unchanged(self):
        assert tokenize_josa_strip("FastAPI retry_x 30") == tokenize_for_bm25("FastAPI retry_x 30")


class TestGetTokenizer:

    def test_default_is_current(self):
        assert get_tokenizer() is tokenize_for_bm25
        assert get_tokenizer(None) is tokenize_for_bm25

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="current"):
            get_tokenizer("nope")

    @pytest.mark.parametrize("name", ["current", "bigram_all", "josa_strip", "kiwi"])
    def test_each_name_resolves(self, name):
        assert get_tokenizer(name) is TOKENIZERS[name]

    def test_setting_selects_tokenizer(self, monkeypatch):
        monkeypatch.setenv("BM25_TOKENIZER", "josa_strip")
        get_settings.cache_clear()
        try:
            assert get_tokenizer() is tokenize_josa_strip
        finally:
            monkeypatch.undo()
            get_settings.cache_clear()

    def test_settings_without_attribute_falls_back(self, monkeypatch):
        monkeypatch.setattr("app.config.get_settings", lambda: object())
        assert get_tokenizer() is tokenize_for_bm25


class TestKiwi:

    def test_korean_nouns(self):
        pytest.importorskip("kiwipiepy")
        tokens = tokenize_kiwi("정산 배치의 재시도 주기는 얼마인가요")
        for word in ("정산", "배치", "주기"):
            assert word in tokens
        assert "는" not in tokens and "의" not in tokens

    def test_ascii_kept_whole(self):
        pytest.importorskip("kiwipiepy")
        tokens = tokenize_kiwi("retry_backoff_seconds 값을 30으로")
        assert "retry_backoff_seconds" in tokens
        assert "30" in tokens
        assert "값" in tokens

    def test_fallback_when_kiwipiepy_missing(self, monkeypatch, caplog):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "kiwipiepy" or name.startswith("kiwipiepy."):
                raise ImportError("no kiwipiepy")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        monkeypatch.setattr(tokenizer_module, "_kiwi", None)
        monkeypatch.setattr(tokenizer_module, "_kiwi_unavailable", False)
        text = "정산 배치의 재시도 주기는 FastAPI"
        with caplog.at_level(logging.WARNING, logger=tokenizer_module.logger.name):
            assert tokenize_kiwi(text) == tokenize_for_bm25(text)
            assert tokenize_kiwi(text) == tokenize_for_bm25(text)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1


class TestTokenizeForIndex:
    """색인용 토큰 재사용: 느린 토크나이저만 저장하고, 결과는 직접 토큰화한 것과 같아야 한다."""

    def setup_method(self):
        from app.core.rag import tokenizer as tk

        tk.clear_token_cache()

    def teardown_method(self):
        from app.core.rag import tokenizer as tk

        tk.clear_token_cache()

    def test_fast_tokenizers_are_not_stored(self):
        from app.core.rag import tokenizer as tk

        text = "배송 추적 서비스의 재시도 간격"
        for name in ("current", "bigram_all", "josa_strip"):
            assert tk.tokenize_for_index(name, text) == tk.get_tokenizer(name)(text)
        assert tk.token_cache_info() == {"entries": 0, "hits": 0, "misses": 0}

    def test_unknown_tokenizer_raises(self):
        import pytest

        from app.core.rag import tokenizer as tk

        with pytest.raises(ValueError):
            tk.tokenize_for_index("nope", "텍스트")

    def test_cached_tokenizer_reuses_tokens(self, monkeypatch):
        from app.core.rag import tokenizer as tk

        calls = []

        def fake(text):
            calls.append(text)
            return text.split()

        monkeypatch.setitem(tk.TOKENIZERS, "kiwi", fake)
        monkeypatch.setattr(tk, "_kiwi_unavailable", False)
        first = tk.tokenize_for_index("kiwi", "가 나 다")
        first.append("바깥에서 고침")  # 돌려받은 목록을 고쳐도 저장된 값은 그대로여야 한다
        assert tk.tokenize_for_index("kiwi", "가 나 다") == ["가", "나", "다"]
        assert tk.tokenize_for_index("kiwi", "가 나 라") == ["가", "나", "라"]
        assert calls == ["가 나 다", "가 나 라"]
        assert tk.token_cache_info() == {"entries": 2, "hits": 1, "misses": 2}

    def test_cache_evicts_least_recently_used(self, monkeypatch):
        from app.core.rag import tokenizer as tk

        monkeypatch.setitem(tk.TOKENIZERS, "kiwi", lambda text: [text])
        monkeypatch.setattr(tk, "_kiwi_unavailable", False)
        monkeypatch.setattr(tk, "TOKEN_CACHE_MAX_ENTRIES", 2)
        tk.tokenize_for_index("kiwi", "a")
        tk.tokenize_for_index("kiwi", "b")
        tk.tokenize_for_index("kiwi", "a")  # a를 최근 사용으로
        tk.tokenize_for_index("kiwi", "c")  # b가 밀려난다
        assert tk.token_cache_info()["entries"] == 2
        before = tk.token_cache_info()["misses"]
        tk.tokenize_for_index("kiwi", "a")
        assert tk.token_cache_info()["misses"] == before
        tk.tokenize_for_index("kiwi", "b")
        assert tk.token_cache_info()["misses"] == before + 1

    def test_fallback_result_is_not_stored(self, monkeypatch):
        from app.core.rag import tokenizer as tk

        # 형태소 분석기가 없어 현행 방식으로 대신한 결과는 저장하지 않는다(나중에 설치되면 섞이지 않게).
        monkeypatch.setattr(tk, "_kiwi_unavailable", True)
        monkeypatch.setitem(tk.TOKENIZERS, "kiwi", tk.tokenize_for_bm25)
        tk.tokenize_for_index("kiwi", "배송 추적")
        assert tk.token_cache_info()["entries"] == 0
