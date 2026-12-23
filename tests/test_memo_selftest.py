import memo_job


def test_selftest_without_model(monkeypatch):
    monkeypatch.setattr(memo_job.llm, "is_installed", lambda key: False)
    log = []
    memo_job.selftest(log.append)
    assert "Word (.docx): OK" in log
    assert "Memo: model ringkasan belum diunduh" in log


def test_selftest_sample_is_long_enough():
    from memo import MIN_CHARS, format_lines, parse_transcript
    assert len(format_lines(parse_transcript(memo_job.SELFTEST_TRANSCRIPT))) >= MIN_CHARS
