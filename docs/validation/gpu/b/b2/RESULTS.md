# B2 自由な形の幾何の CLI 接続

[承認済み計画](../../../../ai/plans/2026-12-09-unified-entry-b2.md)に従い、混合場の YAML を
`validate` → `preview` → `approve` → `run` → `plot` と 3D 線量表示へ接続した。

## ローカル検証

混合場で `cpu_local`、1 cm、10,000 履歴を実行した。100 バッチの格子は
60 × 60 × 40。非ゼロは 35,863 セルで、格子内の付与エネルギーは 10,296.169658543635 MeV だった。
CLI と直接 CPU API の格子・格子外合計・付与合計は全 100 バッチでバイト一致した。
付与エネルギー、質量、Gy/history、相対誤差 R、寄与バッチ数を独立に再計算して照合した。
PNG と 3D HTML を生成し、HTML には表示下限と間引きの適用後に 20,000 セルが入った。

A7 の実機セッションの結果は末尾の「A7 の結果」。実機の前に、偽 VM で梱包、3 バッチ回収後の中断、再開、
直接照合レポートの回収が停止に先行することを確認した。
`launch fake SCENE DIR` は、承認済みの `run.engine: colab` の出力先でこの手順を再現する。
偽 VM は合成データを使うため、回収手順の確認に用いる。

| 検査 | 結果 |
|---|---|
| `pytest tests/test_free_entry.py tests/test_gpu_nvrtc_macros.py -q` | 57 件合格 |
| `pytest tests/ -q` | 1,294 件合格、2 件不合格。保存済み G5 回帰を含め、除外なし |
| `pytest docs/validation/gpu/b/b1/test_b1.py -q` | 22 件合格 |
| 指定コミットとの `free/`・B1 の比較 | 差分なし、終了コード 0 |
| `git status --porcelain` | 全変更が計画の許可範囲内 |

旧 B0 の `test_b07_source_hashes_and_h4_pins` は、GPU パッケージ直下のファイル名と
内容を B0 のコミットに固定している。B2 の計画で指定した `free_entry.py` と
`free_colab.py` の追加、`scene_route.py` の変更で、この固定比較が失敗する。
照合の対象は [旧テスト](../../../../../tests/test_gpu_free_geometry.py#L304) を参照。

旧 G5 A1 の `test_fake_colab_timeout_retry` は全体実行時に期待した 3 件の起動記録のうち
2 件だけを確認して失敗した。同じテストの単独再実行は合格した。
該当のテストと起動役は今回の実装対象外。
[旧テスト](../../../../../tests/test_gpu_g5_a1_drivers.py#L108)

## A7 の実施手順

公開 CLI で [混合場の例](../../../../../examples/therapy/free_mixed.yaml) を生成し、3D 表示の確認後に承認する。
出力先はリポジトリ外の新しいディレクトリを用いる。

```bash
.venv/bin/python -m chatcarlo preview examples/therapy/free_mixed.yaml --out /tmp/b2-a7
.venv/bin/python -m chatcarlo approve examples/therapy/free_mixed.yaml --preview /tmp/b2-a7
.venv/bin/python -m docs.validation.gpu.b.b2.launch a7 examples/therapy/free_mixed.yaml /tmp/b2-a7
```

起動役は公開 CLI の `run` を呼ぶ。VM 内で標準・観測のコンパイルとバッチ 0 の
直接実行 2 回を先に行う。閾値は格子の基準総和に対して 1e-10。本計算のバッチ
0・49・99 の履歴別配列をメモリに保ち、同じ VM の直接実行と照合する。
格子の最大差と絶対差の総和の閾値は、直接実行の格子総和の 1e-9。
履歴別の `outside`・`ledger`・`counts` は全列のバイトを比較する。
`a7_compile.json`、`a7_smoke.json`、`a7_direct.json`、`vm_timing.json` を停止前に回収する。
`transfer_record.json` に回収バイト数とセッション秒数を記録する。

## A7 の結果（2026-12-10、Colab T4、合格）

混合場の例（1,000,000 履歴、100 バッチ、seed 2026120931）を上の手順で実行した。
VM は Tesla T4。条件 `d26cedea…`。

| 検査 | 閾値 | 結果 |
|---|---|---|
| smoke（バッチ 0 の直接実行 2 回） | 格子総和の 1e-10 | 最大差 5.3e-15 MeV、差の総和 5.7e-13 MeV（基準 10,296.17 MeV）、履歴別配列一致 |
| 直接照合 バッチ 0 | 格子総和の 1e-9 | 最大差 3.6e-15 MeV、総和 4.6e-13 MeV、outside・ledger・counts 一致 |
| 直接照合 バッチ 49 | 同上 | 最大差 3.6e-15 MeV、総和 4.5e-13 MeV、一致 |
| 直接照合 バッチ 99 | 同上 | 最大差 3.6e-15 MeV、総和 4.4e-13 MeV、一致 |
| 健全性（バッチ 0） | — | 異常 0、未処理 0、格子外 4e-20 MeV、側面脱出 161 |

本計算は 229 秒（`vm_timing.json`）、VM セッション全体は 1,273 秒、回収 31.2 MB（`transfer_record.json`）。
`dose.npz` は 60 × 60 × 40、最大 6.70e-14 Gy/history（R = 0.044、寄与 100 バッチ）。

計算データ: バッチの JSON・npz と `dose.npz` は手元の一時ディレクトリにあり、判定に使った数値は
この表に転記済みのため消す。
