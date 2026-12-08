# 閉じた段階のキャッシュの退避（2026-10-26）

計画: [2026-10-26-cache-batch-tables-to-drive.md](../../../ai/plans/2026-10-26-cache-batch-tables-to-drive.md)。
決まり: [mv.md](../../../../.claude/rules/mv.md) の「Stage-close data review」。

## 何をどこへ移したか

| 分類 | 対象（`~/.cache/chatcarlo` からの相対パス） | 行き先 | 一覧 |
|---|---|---|---|
| 表＋Drive（K） | `p8g3/colab`、`statsstack/p8f`、`mv_entry/96782f068a81`（`transfer_parts` を除く）、`p8g1/p8g_ref_gate2.npz`、`p8g2/p8g2_ref_gate2.npz`。計 1,340 ファイル、2.29 GB | gmail 側 Drive の `マイドライブ/viveMonte/cache_cold/<同じ相対パス>` | `p8g3_colab.sha256`、`statsstack_p8f.sha256`、`mv_entry_96782f068a81.sha256`、`ref_gate.sha256`。Colab で Drive から取った一覧は `colab_all.sha256`（1,340 件すべて一致） |
| 消す（D） | EGS5 の作業フォルダの `gsdist.dat`・`pgs5job.GSlst`、`p8g1/cli`・`cli_attempt1`、`p8g2/cli`、`mv_entry/96782f068a81/transfer_parts`。計 75 ファイル、5.23 GB | ゴミ箱（Drive には送っていない） | `deleted_20261026.sha256` |

- 元は `~/.Trash/cache_cold_*`（K）と `~/.Trash/cache_deleted_*`（D）に移した。ゴミ箱を空にするのは使用者。
- 2026-10-26 にクローンにした組があるので、空く量は見かけの合計より小さい（K と D で 3.61 GB の計算）。
- 関門の記録:
  - 移す前の必須の検査（`gate_T.txt`、31 件合格・skip 0）
  - 凍結の検査の前後の一覧（`protected_before.json`、`protected_after.json`。どちらも既存の 2 件だけで完全一致）

## 手元に残したもの

- `statsstack/` と `stats4mv/` の `batch_tables.npz`・`.json`（全 10 計算の外側のバッチの表、平均・SEM、N・seed・元のハッシュ）
- `pool_tables.py`（表だけから RESULTS の出力を再現する。通常・`orig`・`detail` の 5 つのモードで、元の `pool.py` の出力とバイト一致）
- キャッシュの小さなファイル（`complete.json`・`identity.json`・`egs5job.out`・入力・`statsstack/out`・`stats4mv/out` など）

## 戻し方

1. Drive の `cache_cold/<相対パス>` を、`~/.cache/chatcarlo/<相対パス>` へ写す。
2. `~/.cache/chatcarlo` で `shasum -a 256 -c <一覧>` を実行して照合する。一覧のパスは `~/.cache/chatcarlo` からの相対パス。
3. D は Drive にない。要るときは作り直す（EGS5 は実行し直すと `gsdist.dat` を作る。束は各段階の `export` で作る）。

| 戻す対象 | 戻すと動くもの |
|---|---|
| `p8g3/colab`、`statsstack/p8f` | `statsstack/pool.py`（表を使わない元の集計）、P8g-3 の再実行・照合 |
| `mv_entry/96782f068a81` | `stats4mv/pool.py` |
| `*_ref_gate2.npz` | P8g-1・P8g-2 の関門 2 |
| （D を作り直したうえで）`p8e/egs`、`statsstack/work`、`stats4mv/work` | P8e・P8f の再実行、EGS5 の追加の計算、P9a の `egs-replay`・`egs-pilot`・`egs` |

## Colab から Drive を照合するときの注意

- `colab drivemount -s <セッション>` は、セッションごとに Google の許可画面の承認が要る（使用者が行う）。
  標準入力に Enter を送るまで待つので、FIFO をつないで背景で動かし、URL を使用者に渡す。
- 承認した直後の 1 回目は `mount failed` になった。同じセッションでもう一度 `drivemount` すると通った（n=1）。
- Drive for desktop のアップロードには時間がかかる（2.29 GB で約 25 分）。Colab から見えるファイル数がそろってから SHA256 を取る。

## 追加: `runs/` の 2 件（2026-12-07）

使用者の指示（容量削減）。どちらもフォルダをまるごと圧縮した（損失なし）。バッチの表は既にあり（`stats4mv/batch_tables.*`、
`docs/validation/gpu/water60_100M/raw_compaction.json`）、~~どのテストもこの 2 件を読まない。~~ **誤り（2026-12-08 に判明）**: `prototypes/mv_electron/tests/test_batch_tables.py` の `stats4mv` の 7 件が `runs/mv_water_4mv_20261024/entry/bundle/condition.json` を読み、退避の後はエラーになる。このテストは丸ごと退避したフォルダを `RETIRED` に登録すれば飛ばす作りだが、登録していなかった。12-08 にいったん Drive から戻した（MD5 3 件・展開後 322 件の SHA256 が一致）が、もう 1 本の GPU の計算 `mv_entry/96782f068a81` も退避済みで再計算に使えないため、使用者の指示で同日 `RETIRED` に `runs/mv_water_4mv_20261024/entry` を登録し、手元の写しは `~/.Trash/runs_mv_water_4mv_entry_restored_20261208/` へ移した（Drive の写しはそのまま）。`test_batch_tables.py` は 17 件合格・14 件 skip・エラー 0。当初「テストのファイルは P9a の凍結の一覧に入る」と書いたのも誤り：このファイルは 10-26 の作成で、P9a の凍結記録 `p9a/protected_start.json`（10-24）には無い。なお P9a の凍結照合（`p9a_data.verify_protected()`）は 12-08 時点で既に止まる。食い違いは `entry/cli.py`・`entry/scene.py`（10-26、P9c の入口）と、テストが一時パスで書き換える `p8g1/faults_gate0.json`・`p8g3/fault_observations.json`（11-06 に書き換え後の内容で commit）の 4 件で、今回の変更とは関係しない。同日、JSON 2 件は `689a8af^` の版に戻して凍結の記録と一致させた。残る 2 件は P9c の入口の変更で、10-26 から [STATUS.md](../STATUS.md) の「APFS クローン」の段落に記録がある。

| 対象（リポジトリからの相対パス、gitignore） | ファイル数 | 圧縮前 → 圧縮後 | Drive（gmail 側）`マイドライブ/chatcarlo_archive/archive/` |
|---|---|---|---|
| `runs/mv_water_4mv_20261024/entry`（4 MV の入口の計算、`bundle`・`results`） | 322 | 742 MB → 257 MB | `runs_mv_water_4mv_20261024_entry.tar.zst` |
| `runs/diag_water_60kev_gpu/add50M_20261026`（60 keV の追加 5,000 万、`dose.npz`・`dose_100M.npz`） | 150 | 265 MB → 241 MB | `runs_diag_water_60kev_gpu_add50M_20261026.tar.zst` |

- 各アーカイブに `.sha256`（全ファイル、親フォルダからの相対パス）と `.origin`（展開先の親フォルダ）を添えた。圧縮の後に展開して全件の
  SHA256 が一致した。Drive の同期フォルダから読み出した MD5 も退避前の一覧
  （`~/.cache/chatcarlo/archive/removed_exports_20261207/runs_drive_md5.txt`）と 6 件とも一致した。
  Drive のサーバー側の大きさ（コネクタの `fileSize`）も 6 件とも手元とバイト単位で一致してから、元を `~/.Trash/runs_cold_originals_20261207/` へ移した
  （展開して照合した写しは `~/.Trash/runs_pack_verify_20261207/`）。手元の写し（`~/.cache/chatcarlo/archive/runs_*`）も 12-07 に消したので、写しは Drive にだけある。
- 戻し方: `zstd -dc <label>.tar.zst | tar -xf - -C "$(cat <label>.origin)"`、その親フォルダで `shasum -a 256 -c <label>.sha256`。

| 戻す対象 | 戻すと動くもの |
|---|---|
| `runs_mv_water_4mv_20261024_entry` | `stats4mv/pool.py`（表を使わない元の集計。`mv_entry/96782f068a81` も要る）、4 MV の入口の結果の再解析 |
| `runs_diag_water_60kev_gpu_add50M_20261026` | `docs/validation/gpu/water60_100M/` の `analyze.py`・`merge.py`、`docs/jsmp133/` の図を作るスクリプト（`60kev_100M`・`ocr60_full_range`・`supporting_data`・`ocr60_out_of_field_100M`。`dose_100M.npz` を読む） |

## 追加: `p9c2/prod_prostate*`（2026-12-07）

使用者の指示（容量削減）。保留の理由だった `seed_ratio` の参照の取り直しは 12-07 に不要と決まった。凍結の一覧（`p9a_data.protected_paths()`、
`~/.cache/chatcarlo/p9a`・`p8e/materials`・`docs/validation/mv/p8*`）に `p9c2` は無い。退避したのは 6 本のチェックポイントだけで、
`p9c2/export`（348 MB、旧 P9c の入口 `entry/seed_condition.py` の既定の束）・`build`・`local` は手元に残した。

| 対象（`~/.cache/chatcarlo` からの相対パス） | ファイル数 | 圧縮前 → 圧縮後 | Drive（gmail 側）`マイドライブ/chatcarlo_archive/archive/` |
|---|---|---|---|
| `p9c2/prod_prostate{,2..6}`（P9c の 600 バッチ、`prostate.npz` など） | 58 | 4.1 GB → 3.8 GB | `p9c2_prod_prostate.tar.zst` |

- `.sha256`（`~/.cache/chatcarlo` からの相対パス）と `.origin` を添えた。圧縮したものを流して読み、58 件の SHA256 が一致した
  （macOS の属性ファイル `._*` 58 件も入っているが中身ではない）。同期フォルダの MD5 は `~/.cache/chatcarlo/archive/removed_exports_20261207_p9c2_md5.txt` と一致。
- Drive のサーバー側の大きさ（コネクタの `fileSize`）が 3,800,240,930 バイトで一致してから、元の 6 本と手元の写しの `.tar.zst` を
  `~/.Trash/p9c2_cold_originals_20261207/` へ移した。写しは Drive にだけある（`.sha256`・`.origin` は `~/.cache/chatcarlo/archive/` にも残した）。
- 注意（Mac で退避用の tar を作るとき）: macOS の `tar` は属性ファイル `._*` を一緒に入れる。今回は照合で 116 件になり手戻りが 1 回出た。次からは `COPYFILE_DISABLE=1 tar ...` で作る（n=1）。
- 戻し方: `zstd -dc p9c2_prod_prostate.tar.zst | tar -xf - -C ~/.cache/chatcarlo`、そこで `shasum -a 256 -c p9c2_prod_prostate.sha256`。

| 戻す対象 | 戻すと動くもの |
|---|---|
| `p9c2_prod_prostate` | `prototypes/mv_electron/p9c_figures/`（P9c の図）、G5 A2b の旧値（`a2b_run/reference.json`、`A2B_RUNBOOK.md`）、`docs/jsmp133` 抄録の距離の再計算 |
