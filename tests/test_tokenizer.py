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
