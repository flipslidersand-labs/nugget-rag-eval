from nugget_rag.chunker import split_sentences


def test_split_basic():
    text = "This is sentence one. This is sentence two. And three!"
    assert len(split_sentences(text)) == 3


def test_split_empty():
    assert split_sentences("") == []


def test_split_single():
    assert split_sentences("Only one sentence") == ["Only one sentence"]


def test_split_japanese():
    """Test CJK sentence splitting with Japanese punctuation."""
    text = "これは最初の文です。これは2番目の文です。3番目です！"
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "これは最初の文です。"
    assert sentences[1] == "これは2番目の文です。"
    assert sentences[2] == "3番目です！"


def test_split_mixed_japanese_english():
    """Test mixed Japanese and English sentences."""
    text = "Hello world。これは日本語です。And English again!"
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "Hello world。"
    assert sentences[1] == "これは日本語です。"
    assert sentences[2] == "And English again!"


def test_split_japanese_question():
    """Test Japanese question mark."""
    text = "質問です？答えはここ。"
    sentences = split_sentences(text)
    assert len(sentences) == 2
    assert sentences[0] == "質問です？"
    assert sentences[1] == "答えはここ。"


def test_split_keeps_decimals_intact():
    """#198: '0.5' / '88.3%' must not be cut at the decimal point."""
    text = "We add noise with a probability of 0.5 at a random SNR. It accounts for 88.3% of the variance."
    sentences = split_sentences(text)
    assert sentences == [
        "We add noise with a probability of 0.5 at a random SNR.",
        "It accounts for 88.3% of the variance.",
    ]


def test_split_keeps_inline_abbreviation_without_space():
    """'Fig.2' and 'v1.2.3' have no whitespace after the dot, so they stay whole."""
    sentences = split_sentences("See Fig.2 for details. Version v1.2.3 is used.")
    assert sentences == ["See Fig.2 for details.", "Version v1.2.3 is used."]


def test_split_japanese_with_decimal():
    """CJK terminators still split without whitespace; decimals inside are kept."""
    sentences = split_sentences("精度は0.95です。次の文です。")
    assert sentences == ["精度は0.95です。", "次の文です。"]


def test_split_keeps_abbreviations_intact():
    """#283: abbreviations / figure refs followed by a space must not end a sentence."""
    cases = [
        "Smith et al. 2020 showed gains.",
        "Dense retrievers, e.g. BM25 variants, are strong.",
        "Fig. 3 shows the latency.",
        "The bound follows from Eq. (2) directly.",
        "Ours beats dense vs. sparse baselines.",
        "That is, i.e. the same thing.",
        "See Sec. 4 and cf. Table 2.",
        "Results are in Table No. 5 below.",
    ]
    for case in cases:
        assert split_sentences(case) == [case]


def test_split_abbreviation_is_case_insensitive():
    assert split_sentences("fig. 3 shows it. FIG. 4 too.") == ["fig. 3 shows it.", "FIG. 4 too."]


def test_split_after_abbreviation_still_splits_real_boundary():
    text = "Smith et al. 2020 showed gains. Fig. 3 shows it. Done."
    assert split_sentences(text) == ["Smith et al. 2020 showed gains.", "Fig. 3 shows it.", "Done."]


def test_split_sentence_ending_in_non_abbreviation_word_splits():
    assert split_sentences("We evaluate on Fig data. Then we stop.") == [
        "We evaluate on Fig data.",
        "Then we stop.",
    ]


def test_split_no_as_answer_word_splits():
    assert split_sentences("The answer is no. Next we go.") == ["The answer is no.", "Next we go."]


def test_split_sentence_final_etc_splits_before_capital():
    assert split_sentences("See etc. Next.") == ["See etc.", "Next."]


def test_split_sentence_final_et_al_splits_before_capital():
    assert split_sentences("Smith et al. Then we ran it.") == ["Smith et al.", "Then we ran it."]


def test_split_sec_as_unit_splits_but_section_ref_stays():
    assert split_sentences("We tested 5 sec. Then it ended.") == [
        "We tested 5 sec.",
        "Then it ended.",
    ]
    assert split_sentences("See Sec. 4 for details.") == ["See Sec. 4 for details."]


def test_split_roman_numeral_section_ref_stays_joined():
    cases = [
        "See Sec. IV for details.",
        "See Sec. II, Sec. III and Table No. VII.",
        "Results (Sec. X) differ.",
        "See Sec. I, then Sec. V.",
        "See Sec. I.",
    ]
    for case in cases:
        assert split_sentences(case) == [case]


def test_split_roman_like_sentence_start_after_sec_still_splits():
    assert split_sentences("We waited 5 sec. I think it ended.") == [
        "We waited 5 sec.",
        "I think it ended.",
    ]
    assert split_sentences("It took 5 sec. I am sure.") == ["It took 5 sec.", "I am sure."]
    assert split_sentences("It took 5 sec. I'm sure.") == ["It took 5 sec.", "I'm sure."]
    assert split_sentences("See Sec. IVY is here.") == ["See Sec.", "IVY is here."]
    # Lowercase "no." / "sec." (answer word, seconds) never join a roman numeral.
    assert split_sentences("See sec. IV for details.") == ["See sec.", "IV for details."]
    cases = [
        ("The answer is no. CI is needed.", ["The answer is no.", "CI is needed."]),
        ("The answer is no. CV scores rose.", ["The answer is no.", "CV scores rose."]),
        ("The answer is no. C is a language.", ["The answer is no.", "C is a language."]),
        ("The answer is no. VC funding fell.", ["The answer is no.", "VC funding fell."]),
        ("We waited 5 sec. X is next.", ["We waited 5 sec.", "X is next."]),
        ("We waited 5 sec. CLI tools were slow.", ["We waited 5 sec.", "CLI tools were slow."]),
    ]
    for text, expected in cases:
        assert split_sentences(text) == expected
    assert split_sentences("The answer is no. Iverson agrees.") == [
        "The answer is no.",
        "Iverson agrees.",
    ]


def test_split_mid_sentence_abbreviation_stays_before_lowercase_digit_or_paren():
    cases = [
        "Apples, etc. are fine.",
        "Apples, etc. (and more) are fine.",
        "Smith et al. (2020) showed gains.",
        "Dense vs. sparse retrieval.",
        "Dense vs. 2 sparse retrievers.",
        "Fig. 3 shows it.",
        "Use tools, e.g. the parser.",
        "That is, i.e. the same.",
    ]
    for case in cases:
        assert split_sentences(case) == [case]


def test_split_vs_stays_joined_before_capitalized_acronym():
    assert split_sentences("Compare BM25 vs. DPR here.") == ["Compare BM25 vs. DPR here."]
    assert split_sentences("BM25 vs. dense retrieval.") == ["BM25 vs. dense retrieval."]


def test_split_sentence_final_abbreviation_known_trade_off():
    # An uppercase continuation after "et al." is read as a new sentence even mid-sentence.
    assert split_sentences("Smith et al. We showed gains.") == ["Smith et al.", "We showed gains."]


def test_split_keeps_parenthesized_abbreviations_intact():
    assert split_sentences("Scores (e.g. BM25) vary. See [Fig. 3] for details.") == [
        "Scores (e.g. BM25) vary.",
        "See [Fig. 3] for details.",
    ]


def test_split_keeps_closing_quote_with_cjk_sentence_end():
    # #304: the closing 」 belongs to the sentence whose 。 sits inside the quote.
    assert split_sentences("結果は「改善した。」と述べた。") == [
        "結果は「改善した。」",
        "と述べた。",
    ]


def test_split_closing_bracket_stays_before_next_sentence():
    assert split_sentences("結果は「改善した。」次に進む。") == [
        "結果は「改善した。」",
        "次に進む。",
    ]
    assert split_sentences("精度は高い（改善した。）次に進む。") == [
        "精度は高い（改善した。）",
        "次に進む。",
    ]


def test_split_closers_after_each_terminator_and_bracket_kind():
    for closer in "」』）)】]〕》〉｝}”’":
        for end in "。！？":
            text = f"A{end}{closer}B。"
            assert split_sentences(text) == [f"A{end}{closer}", "B。"], text


def test_split_keeps_stacked_closers():
    assert split_sentences("「彼は行く。」）次だ。") == ["「彼は行く。」）", "次だ。"]


def test_split_closer_only_tail_is_not_a_sentence():
    assert split_sentences("「改善した。」") == ["「改善した。」"]
    assert split_sentences("一文目。二文目。」") == ["一文目。", "二文目。」"]


def test_split_consecutive_cjk_terminators_are_one_sentence_end():
    # "！！" / "？！" / "。。" must not leave a symbol-only sentence.
    assert split_sentences("すごい！！次") == ["すごい！！", "次"]
    assert split_sentences("本当ですか？！はい") == ["本当ですか？！", "はい"]
    assert split_sentences("終わり。。次") == ["終わり。。", "次"]
    assert split_sentences("終わり。。。次") == ["終わり。。。", "次"]
    assert split_sentences("すごい！？ 次") == ["すごい！？", "次"]
    assert split_sentences("えっ…！？　まさか。") == ["えっ…！？", "まさか。"]


def test_split_consecutive_terminators_keep_closers_with_previous_sentence():
    assert split_sentences("「まさか！？」と言った。次") == ["「まさか！？」", "と言った。", "次"]
    assert split_sentences("なに？！」と彼は言った。次") == ["なに？！」", "と彼は言った。", "次"]


def test_split_consecutive_terminators_never_yield_symbol_only_sentence():
    texts = [
        "すごい！！次",
        "本当ですか？！はい",
        "終わり。。次",
        "えっ…！？　まさか。",
        "「まさか！？」と言った。",
    ]
    for text in texts:
        for sentence in split_sentences(text):
            assert sentence.strip("。！？」") != "", (text, sentence)


def test_split_single_terminator_output_is_unchanged():
    assert split_sentences("今日は晴れ。明日は雨。") == ["今日は晴れ。", "明日は雨。"]
    assert split_sentences("すごい！ 次") == ["すごい！", "次"]
    assert split_sentences("Hello world. This is 0.5 and Fig.2. Next one! Really? Yes.") == [
        "Hello world.",
        "This is 0.5 and Fig.2.",
        "Next one!",
        "Really?",
        "Yes.",
    ]
    assert split_sentences("RAG は検索拡張生成です。It uses BM25. 精度は88.3%です。次へ。") == [
        "RAG は検索拡張生成です。",
        "It uses BM25.",
        "精度は88.3%です。",
        "次へ。",
    ]


def test_split_consecutive_terminators_rejoin_to_the_source():
    from nugget_rag.retriever import _join_nuggets

    for text in ["すごい！！次", "本当ですか？！はい", "終わり。。次", "終わり。。。次"]:
        sentences = split_sentences(text)
        assert _join_nuggets(sentences, list(range(len(sentences)))) == text


def test_split_after_ascii_terminator_with_closing_quote_or_bracket():
    assert split_sentences('He said "stop." Then he left.') == ['He said "stop."', "Then he left."]
    assert split_sentences("It works (see Smith.) The end.") == [
        "It works (see Smith.)",
        "The end.",
    ]
    assert split_sentences("値は (0.5.) 次へ。") == ["値は (0.5.)", "次へ。"]


def test_split_after_each_ascii_terminator_and_closer_kind():
    for closer in "\"')]”’":
        for end in ".!?":
            text = f"A{end}{closer} B."
            assert split_sentences(text) == [f"A{end}{closer}", "B."], text


def test_split_after_ascii_terminator_with_stacked_closers():
    assert split_sentences('He said (see "Smith.") Then left.') == [
        'He said (see "Smith.")',
        "Then left.",
    ]


def test_split_closer_followed_by_lowercase_stays_one_sentence():
    assert split_sentences('"Why?" he asked. Then he left.') == [
        '"Why?" he asked.',
        "Then he left.",
    ]


def test_split_closer_followed_by_spaces_then_lowercase_stays_one_sentence():
    # Backtracking into the whitespace run must not cut between the spaces.
    assert split_sentences('He said "stop."  and then left.') == ['He said "stop."  and then left.']


def test_split_closer_boundary_keeps_decimals_and_abbreviations():
    assert split_sentences('The score (0.5) rose. See "Fig.2" for it.') == [
        "The score (0.5) rose.",
        'See "Fig.2" for it.',
    ]
    assert split_sentences("Use (e.g. BM25) here. Next.") == ["Use (e.g. BM25) here.", "Next."]
    assert split_sentences('Smith et al. wrote "x." Next one.') == [
        'Smith et al. wrote "x."',
        "Next one.",
    ]


def test_split_et_al_inside_parentheses_stays_joined_before_non_capital():
    text = "Prior work (Smith et al.) 2020 was cited."
    assert split_sentences(text) == [text]
    text = "Prior work [Smith et al.] 2020 was cited."
    assert split_sentences(text) == [text]
    text = "Fruit (apples, etc.) 5 kinds were sold."
    assert split_sentences(text) == [text]


def test_split_et_al_inside_parentheses_splits_before_capital():
    assert split_sentences("(see Smith et al.) We showed gains.") == [
        "(see Smith et al.)",
        "We showed gains.",
    ]
    assert split_sentences("Fruit (apples, etc.) Then we left.") == [
        "Fruit (apples, etc.)",
        "Then we left.",
    ]


def test_split_always_joined_abbreviations_stay_joined_before_a_closer():
    for text in [
        "(see Fig.) Then it ends.",
        "[see Fig.] Then it ends.",
        "(see Eq.) Then it ends.",
        "(cf.) Then it ends.",
        "(vs.) Then it ends.",
        "(i.e.) Then it ends.",
        "(e.g.) Then it ends.",
        "(see (e.g.)) Then it ends.",
    ]:
        assert split_sentences(text) == [text], text


def test_split_no_and_sec_do_not_join_before_a_closer():
    # A numeral never follows a closer directly, so "no.)" / "Sec.)" end the sentence.
    assert split_sentences("(that is no.) 5 people left.") == ["(that is no.)", "5 people left."]
    assert split_sentences("(see Sec.) 4 has more.") == ["(see Sec.)", "4 has more."]
    assert split_sentences('He said "No." Then left.') == ['He said "No."', "Then left."]


def test_split_closer_followed_by_non_ascii_lowercase_stays_one_sentence():
    for text in [
        'He said "stop." été was hot.',
        "He said (see Smith.) été was hot.",
        '"Why?" über alles.',
        '"Stop!" это было.',
        "He said ('stop.') été was hot.",
    ]:
        assert split_sentences(text) == [text], text


def test_split_closer_followed_by_non_lowercase_still_splits():
    assert split_sentences('He said "stop." Été was hot.') == ['He said "stop."', "Été was hot."]
    assert split_sentences('He said "stop." 5 more people left.') == [
        'He said "stop."',
        "5 more people left.",
    ]
    # Without a closer the lowercase rule never applied: unchanged.
    assert split_sentences("He left. été was hot.") == ["He left.", "été was hot."]


def test_split_closer_boundary_residuals_keep_real_boundaries():
    assert split_sentences('He said "stop." Then Smith et al. (2020) showed gains.') == [
        'He said "stop."',
        "Then Smith et al. (2020) showed gains.",
    ]
    assert split_sentences("See (Fig. 2) now. Then (Smith et al.) We left.") == [
        "See (Fig. 2) now.",
        "Then (Smith et al.)",
        "We left.",
    ]


def test_split_quote_led_abbreviation_stays_one_sentence():
    # A quote opening the abbreviation word ("Fig.) is peeled like "(" / "[": same sentence.
    for text in [
        'See "Fig. 2" for it.',
        "See 'Fig. 2' for it.",
        "See “Fig. 2” for it.",
        "See ‘Fig. 2’ for it.",
        'Use "e.g. a cat" here.',
        'He said "No. 5" was it.',
    ]:
        assert split_sentences(text) == [text], text
    # A quote before a word that is not an abbreviation changes nothing.
    assert split_sentences('He said "stop. Then left.') == ['He said "stop.', "Then left."]
    assert split_sentences('He said "No." Then left.') == ['He said "No."', "Then left."]


def test_split_eds_in_a_reference_list_stays_joined():
    assert split_sentences("In Lee and Wu (eds.) Proceedings of ACL. Then we left.") == [
        "In Lee and Wu (eds.) Proceedings of ACL.",
        "Then we left.",
    ]
    assert split_sentences("In Lee and Wu (eds.), Proceedings of ACL. Then we left.") == [
        "In Lee and Wu (eds.), Proceedings of ACL.",
        "Then we left.",
    ]
    assert split_sentences("Edited by Lee and Wu eds. Proceedings of ACL.") == [
        "Edited by Lee and Wu eds. Proceedings of ACL."
    ]
    # "ed." alone is not an abbreviation here: "was ed." can end a sentence.
    assert split_sentences("The text was ed. Then we left.") == [
        "The text was ed.",
        "Then we left.",
    ]
