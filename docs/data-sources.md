# 同梱データの出典とライセンス

[LICENSE](../LICENSE)（MIT）はこのリポジトリのコードが対象。`data/chunks_large.json` に含まれる論文の本文は各論文の著者の著作物で、
arXiv に登録されたライセンスに従う。ここに、同梱している論文と、その確認結果を記録する。

## 同梱している論文

`data/chunks_large.json` は次の 4 本の本文の抜粋だけを含む。4 本とも arXiv に登録されたライセンスは
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

| arXiv ID | 題名 | 著者 | ライセンス |
|---|---|---|---|
| [2511.07482](https://arxiv.org/abs/2511.07482) | Alignment-Constrained Dynamic Pruning for LLMs: Identifying and Preserving Alignment-Critical Circuits | Dev Patel, Gabrielle Gervacio, Diekola Raimi, Kevin Zhu, Ryan Lagasse, Gabriel Grand, Ashwinee Panda, Maheep Chaudhary | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [2512.06812](https://arxiv.org/abs/2512.06812) | Large Language Model-Based Generation of Discharge Summaries | Tiago Rodrigues, Carla Teixeira Lopes | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [2601.10849](https://arxiv.org/abs/2601.10849) | Cooperative UAVs for Remote Data Collection under Limited Communications: An Asynchronous Multiagent Learning Framework | Cuong Le, Symeon Chatzinotas, Thang X. Vu | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [2602.10161](https://arxiv.org/abs/2602.10161) | Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms and Efficient Alignment | Kun Wang, Zherui Li, Zhenhong Zhou, Yitong Zhang, Yan Mi, Kun Yang, Yiming Zhang, Junhao Dong, Zhongxiang Sun, Qiankun Li, Yang Liu | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

**原文からの変更:** チャンクは、論文の本文を約 300 語の単位に分割し、一部を結合したもの。原文そのままではない。
チャンクの `paper_id` と arXiv ID の対応は [`nugget_rag/paper_registry.py`](../nugget_rag/paper_registry.py)。

**確認の方法:** 2026-11-29 に、arXiv の OAI-PMH の `<license>` 要素と各論文の abs ページで確認した（題名と著者も同じ OAI-PMH の記録から写した）。
4 本とも版は v1 のみで、v1 の abs ページも CC BY 4.0。

## 同梱していない論文

次の 6 本は、arXiv に登録されたライセンスが CC BY 4.0 ではないため、本文を同梱しない（上と同じ方法で 2026-11-29 に確認）。

| arXiv ID | 題名 | arXiv に登録されたライセンス |
|---|---|---|
| [2410.10071](https://arxiv.org/abs/2410.10071) | Content Caching-Assisted Vehicular Edge Computing Using Multi-Agent Graph Attention Reinforcement Learning | [arXiv 非独占配布ライセンス](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| [2508.11836](https://arxiv.org/abs/2508.11836) | Finite Automata Extraction: Low-data World Model Learning as Programs from Gameplay Video | [CC BY-NC-ND 4.0](http://creativecommons.org/licenses/by-nc-nd/4.0/) |
| [2508.11845](https://arxiv.org/abs/2508.11845) | AVEX: What Matters for Animal Vocalization Encoding | [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/) |
| [2509.25673](https://arxiv.org/abs/2509.25673) | Mitigating Biases in Language Models via Bias Unlearning | [arXiv 非独占配布ライセンス](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| [2608.06495](https://arxiv.org/abs/2608.06495) | ConstructCIE: A Dataset for Extracting Causal Information from Construction Accident Narratives | [arXiv 非独占配布ライセンス](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |
| [2608.07458](https://arxiv.org/abs/2608.07458) | CoinRAG: Contextualized Information Nugget KV Cache Reuse for Long-Context RAG | [arXiv 非独占配布ライセンス](http://arxiv.org/licenses/nonexclusive-distrib/1.0/) |

この 6 本について、`eval/gold_set.json` と `eval/gold_set_hard.json` には、gold の根拠として最大 11 語の短い引用（`answer_spans`）が残っている。
チャンクのような本文のまとまりは含まない。

## 同梱データを変えるとき

- `data/chunks_large.json` に論文を足す前に、上と同じ方法でライセンスを確認し、この表を更新する。
- 同梱を許す論文の集合は `tests/test_gold_files.py` の `BUNDLED_ARXIV_IDS` に固定してある。表と合わせて直す。
- CI の実データゲートは、同梱した論文の質問だけを集めた `eval/gold_set_ci.json`（`eval/gold_set.json` の 19 件のうち 8 件）を使う。
  同梱していない論文の質問は、プールにその論文が無いため 0 点になる。
- 同梱していない 6 本を含む 10 論文・19 件の評価は、チャンクを `scripts/fetch_papers.py` で取得して行う（[README](../README.md) の「実行」）。
