# 分析: nugget-rag-eval

- 更新日: 2026-12-27
- 対象: `30b5808`
- 結論: 方式の弱さまで数字で示し、テストも厚い。一番の弱点は、CI の回帰チェックが実際の文章でなく、各チャンクの先頭 200 字の断片と易しい 8 問だけで回ること。

このファイルは、改修の前に読む指針と問題点の一覧です。数字の推移は [metrics.csv](metrics.csv)、リポの概要は [README](../README.md) にあります。コードは動かしていません。書いてあるのは、リポの中身と GitHub の記録から言えることだけです。評価の数値は README と基準値ファイルの記録で、測り直していません。

言葉の説明: 「nugget」は、検索で当たったチャンクから質問に近い文だけを抜き出したもの。「full-chunk」はチャンク全文。「難問」は `eval/gold_set_hard.json` の 37 問。

## 指針

- 文の分割・採点・選択(`nugget_rag/chunker.py`・`scorer.py`・`retriever.py`)を変えたら、`.github/workflows/ci.yml` の `eval-regression` と同じ 2 つのコマンドを手元で通す。CI は難問を測らない(R1)。難問を測れなかったときは、PR に「難問は未測定」と書く。
- `eval/baseline_gold.json` と `eval/baseline_hard.json` は、意図した変更のときだけ更新し、前後の値を PR 本文に書く。検査を通すために基準値を下げない。
- 評価の数値を書くときは、候補プールの作り方・照合方式(`exact` か `normalized`)・窓・件数を必ず添える。作り方の違うプールの数値を直接比べない。
- `data/` に論文を足すのは、CC BY 4.0 と確かめたものだけ。`docs/data-sources.md` の表と `tests/test_gold_files.py` の `BUNDLED_ARXIV_IDS` を同じ PR で直す。
- 実行時の依存を足さない(ADR-002)。`nugget_rag/scorer.py` から `embedder.py` を import しない。`tests/test_vectors_and_layering.py` が止める。
- CLI の入力と書き出しの失敗は、`eval/cli_helpers.py` の `load_json`・`write_json_or_exit` を使い、`[ERROR]` と終了コード 1 で終わらせる。スクリプトごとに書き直さない。
- 回帰チェックの条件を変えたら、`ci.yml`・`docs/spec/cli-and-data-formats.md`・README・`CONTRIBUTING.md`・`docs/design.md` を同じ PR で直す。今は後ろの 3 つが遅れている(R7)。

## 観点別の評価

| 観点 | 評価 | 根拠 |
|---|---|---|
| 目的と構成 | 良い | 「導入する前に測る」に絞った 85 ファイル。コア(`nugget_rag/`)・評価(`eval/`)・道具(`scripts/`)に分かれ、実行時の依存は 0。層の向きはテストで守っている。ただし、導入するかを決める基準がまだ無い(R5) |
| 評価データの質 | 注意 | 難問 37 問のうち 28 問は人が未確認(R4)。難問の候補プールは PDF の版で変わるが、版を固定する仕組みが無い(R2)。CI のデータは断片(R1) |
| 正しさとテスト | 注意 | コード 3,749 行に対しテスト 10,768 行、`def test_` は 891 個。CI は実データの Recall と MRR の低下を許容 0 で止める。弱いのは CI の問題の易しさ(R1)と、`exact` 照合の食い違い(R6)。`scripts/` の 1,377 行はカバレッジの計測から外れている(`pyproject.toml` の `omit`) |
| 運用と監視 | 良い | 直近 100 件の実行(2026-11-29〜12-26)に失敗は 0 件。残る 1 件は承認待ち(R3)。Action は SHA で固定し、全ジョブに時間の上限がある |
| 進み方 | 注意 | 2026-11-29 までの 7 日で 90 本をマージした(`docs/metrics.csv`)が、12-19 を最後にマージが無い。open の Issue は 7 件で、うち 4 件に `needs-human` が付く。open の PR は 3 本 |
| 文書 | 注意 | 測定の条件と限界を README に詳しく書き、最初の採用推奨を撤回した経緯も残している。一方、CI の説明は今の動きより古く(R7)、CHANGELOG は 2026-11-23 で止まっている(R8) |

補足: `CONTRIBUTING.md` は、`main` の必須チェックを `gitleaks` だけと書いている。実際の設定は未確認。マージの前に、`test` と `eval-regression` も緑であることを見る。

## 改善点

### R1 CI の回帰チェックに、論文 4 本の全文と難問 14 問を足す

- 優先: 高
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: CI が使う `data/chunks_large.json` は 11 チャンクで、元の断片 1 つあたり平均 201 字(文字数の合計を `chunk_indices` の数で割った値)。README の「旧結果」の節が「実チャンクではない」とした、先頭 200 字の断片をつないだ形と同じ。`eval/gold_set_ci.json` の 8 問は、答えの多くが論文の題名の一部で、Recall は両方式とも 1.0 に張り付いている。同じ 4 論文の難問は 14 問あるが、答えがこのデータに含まれるものは `exact` でも空白と記号を無視しても 0 問。難問の成績を落とす変更は、CI では見えない
- 直し方: 4 論文は CC BY 4.0 で、版も v1 だけ(`docs/data-sources.md`)。PDF のある環境で `scripts/build_pool_from_pdfs.py` を使い、4 論文だけの全文プールを作って `data/` に入れる(`.gitignore` の例外と出典の説明も足す)。難問から 14 問を抜いた gold と、`--write-baseline` で書いた基準値を `eval/` に置き、`ci.yml` に 1 ステップ足す。今の 8 問の検査は残す
- 完了条件: CI のログに 14 問の Recall と MRR が出る。文を選ぶ順番をわざと逆にした PR で、このステップが赤になる
- Issue: なし

### R2 候補プールの同一性を、基準値との比較で確かめる

- 優先: 高
- 観点: 評価データの質
- 状態: 未着手
- 根拠: `eval/check_regression.py` の `check_baseline` は `top_k`・`match`・`nugget_window`・`gold`・`n` を照合するが、プールは見ない。基準値の `pool` は手書きの説明文。`eval/baseline_hard.json` の説明では、PDF を全部最新版にすると 354 チャンクが 360 になり、nugget の Recall は 0.27 から 0.243 に下がる。差の 0.027 は許容の 0.05 より小さいので、違うプールで測っても黙って通る。使う PDF の版も、説明文に「2026-12-03 時点の最新版」とあるだけで、後から同じものを集められない
- 直し方: `--write-baseline` に、チャンク数と、チャンク本文から計算した SHA-256 を書かせる。`check_baseline` は、違えば既にある「比較不能」の扱いにする。キーの無い古い基準値は今までどおり照合しない。あわせて、10 論文の arXiv の版と PDF の SHA-256 の一覧を `eval/` に置き、`build_pool_from_pdfs.py` が違いを警告する
- 完了条件: 本文を 1 文字変えたプールで比べると「比較不能」になるテストがある。`baseline_hard.json` と `baseline_gold.json` の両方に指紋が入っている
- Issue: なし

### R3 応答の解析エラーで取得全体が止まる不具合の PR を取り込む

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `scripts/fetch_papers.py` は、論文ごとの失敗を `FetchError` として数えて先へ進む作り。だが応答の解析で出る `RecursionError` は変換されないので、1 件で全体が止まる。結果は最後にまとめて書くため、取得済みの分も残らない。直す PR #508 は 2026-12-22 に fork から届き、CI は承認待ち(`action_required`)のまま動いていない
- 直し方: 人が差分を読んで CI の実行を承認し、緑を確かめて取り込む。同じ直しを別の PR で作らない
- 完了条件: #508 の CI が全部緑でマージされ、#503 が閉じている
- Issue: #503

### R4 難問の残り 28 問を人が確認する

- 優先: 中
- 観点: 評価データの質
- 状態: 未着手
- 根拠: README の「限界」によると、起草した 40 問のうち人が判定したのは 12 問で、3 問を外した。残る 37 問のうち 28 問は、AI が原文を読んだだけで人は未確認。人の判定と比べた AI の査読は、人が外した 3 問を見逃したり、良い問題に誤警報を出したりしている。「難問では nugget が大きく劣る」という今の結論は、この 37 問に乗っている
- 直し方: #228 の順に、38 番の扱い、AI が直した問題、残りの抜き取りを人が見る。判定は `scripts/apply_gold_review.py` で反映し、件数が変われば基準値と README の表を同じ PR で作り直す。AI の判定を人の確認として数えない
- 完了条件: #228 の受入条件が全部埋まり、README と ADR-003 から「人の確認は途中」が消えている
- Issue: #228

### R5 導入するかの基準を決め、ADR に書き切る

- 優先: 中
- 観点: 目的と構成
- 状態: 未着手
- 根拠: このリポの目的は導入の判断で、ADR-001 も「評価結果が出てから導入を判断する」と決めている。だが README は「採否は利用側の要件で決まる」で止まり、Recall の低下をどこまで許すかの数字が無い。ADR-003 は Draft のままで、見直しの期限は 2026-12-13 から 2026-12-27 に延ばされている。CI のゲートはもう動いているのに、難問の確認(R4)が終わるまで確定できない形になっている
- 直し方: ADR-003 は、動いている CI のゲートだけに絞って Accepted にし、難問の確認は #228 に任せる。導入の判断は新しい ADR にし、`recall_retained`(Recall の保持率)と `token_ratio`(語数の比)の下限・上限を先に決めてから、今の数値を当てはめる。基準の数字は人が決める
- 完了条件: `docs/adr/` に Draft が無く、導入する・しない・保留のどれかと、覆す条件が書かれた ADR がある
- Issue: #306(ADR-003 の状態の判断が残り)

### R6 nugget の文のつなぎ方を、原文どおりにする

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `nugget_rag/chunker.py` の `split_sentences` は文の間の空白を捨て、`retriever.py` の `_join_nuggets` は空白 1 つ(日本語の句点の後は 0)でつなぎ直す。原文の文間が改行や二重の空白だと、`exact` 照合で nugget だけが当たり、full-chunk は外れることがある。README の「`nugget_only` は構造上常に 0」と合わない。コードを読んで確かめたもので、実行はしていない。#319 には、同梱の gold 3 本では食い違い 0 件という記録がある
- 直し方: `split_sentences` の中で原文の位置を持ち、隣り合う文は原文から切り出してつなぐ。離れた文の間の印(`_SEAM`)は変えない。評価側で空白をならす直し方は、日本語の句点の後の空白が残るので採らない
- 完了条件: 文間が改行・二重の空白・句点の後の空白の 3 通りで、隣り合う文の nugget が原文の一部になるテストが `tests/test_nugget_join.py` にある。`eval-regression` の値が変わらない
- Issue: #319(受け箱の 1 項目)

### R7 回帰チェックの説明を、今の CI に合わせる

- 優先: 中
- 観点: 文書
- 状態: 未着手
- 根拠: CI の実データの検査は、2026-12-19 の #507 から `--baseline eval/baseline_gold.json --max-drop 0.0` で MRR も見る。README の「CI 回帰チェック」と `CONTRIBUTING.md` の CI の表と `docs/design.md` は、しきい値 0.95 だけの説明のまま。`CONTRIBUTING.md` は `baseline_gold.json` の更新の決まりと `internal-info` ジョブにも触れていない。`docs/design.md` は文選びを `scorer.top_nuggets` と書くが、実際は `retriever.select_nuggets` が `rank_sentences` を使う。README は全論文から探す条件を「未測定(`evaluate.py` に指定がない)」と書くが、`scripts/make_eval_report.py` はその条件も測れる
- 直し方: README のコマンドを `ci.yml` と同じ引数にし、残りの文書は `docs/spec/cli-and-data-formats.md` へのリンクに寄せて、説明の重複を減らす。README のコマンドが `ci.yml` と同じ引数かを見るテストを `tests/` に足す
- 完了条件: README と `ci.yml` の引数がずれると落ちるテストがある。`docs/design.md` に `top_nuggets` が残っていない
- Issue: なし

### R8 手で写す CHANGELOG をやめ、次の版を切る

- 優先: 低
- 観点: 文書
- 状態: 未着手
- 根拠: 最後の版は 2026-08-21 の v2.0.0 で、そこから 240 コミット進んでいる。`CHANGELOG.md` は `feat`・`fix`・`refactor` の PR を載せる決まりだが、最後の更新は 2026-11-23 で、62 本が載っていない(git log の題名と突き合わせて数えた)。README は「それ以降の変更は CHANGELOG を参照」と案内している。題名から作るスクリプトもリポに無い
- 直し方: `Unreleased` の節を、マージ済み PR の検索へのリンク 1 行に替える。版を切るときに `gh release create --generate-notes` で本文を作り、CHANGELOG には版ごとのリンクだけを残す。v2.0.0 より後の評価値はトークナイザの修正で変わっているので、版の説明にそのことを書く。タグを打つのは人
- 完了条件: v2.0.0 より新しいリリースがあり、`CHANGELOG.md` の `Unreleased` に手で写した一覧が無い
- Issue: なし

### R9 使われていない分岐と関数を消す

- 優先: 低
- 観点: 目的と構成
- 状態: 未着手
- 根拠: `nugget_rag/scorer.py` の `top_nuggets` と `top_nugget_indices` を呼ぶのはテストだけで、`eval/` と `scripts/` からは呼ばれない。`eval/evaluate.py` の `uses_ranking` は 2 つの方式とも True なので、False の側は通らない。`evaluate()` の古い引数を受ける `_fold_legacy` は、`scripts/make_eval_report.py` と `scripts/sweep_embed_weight.py` がまだ使っている
- 直し方: 2 つのスクリプトを `EvalConfig` に移してから `_fold_legacy` を消す。`uses_ranking` の分岐も消す。`top_nuggets` のテストは、同点の順番や次元の不一致など意味のあるものを `rank_sentences` と `expand_window` のテストに移してから、関数を消す。R6 とは別の PR にする
- 完了条件: `git grep -nE 'top_nugget|uses_ranking|_fold_legacy' -- '*.py'` が 0 件で、カバレッジ 90% と `eval-regression` が通る
- Issue: #319(受け箱の 1 項目)
