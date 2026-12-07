# G5 のキャッシュの退避（2026-12-07）

G5 の各段階（A0〜A4u、混合精度）が閉じたので、`~/.cache/chatcarlo/g5/` の生データを段階を閉じたときの見直し
（`.claude/rules/mv.md` の「Stage-close data review」）に従って分けた。使用者の指示（容量削減）。

## 何をどこへ移したか

| 分類 | 対象（`~/.cache/chatcarlo/` からの相対パス） | ファイル数 | 圧縮前 → 圧縮後 | 行き先 |
|---|---|---|---|---|
| Drive | `g5/a3/therapy_bundle_2026-11-01`（A3 の T4 で使った旧い束） | 5 | 278 MB → 257 MB | gmail 側 Drive `マイドライブ/chatcarlo_archive/archive/g5_a3_therapy_bundle_2026-11-01.tar.zst` |
| Drive | `g5/a3/runs`（A3 の T4 の 2 本の結果・承認・`transfer/source.zip`） | 420 | 185 MB → 193 MB | 同 `g5_a3_runs.tar.zst` |
| Drive | `g5/a2/gates`（A2 の関門の回収分） | 813 | 455 MB → 335 MB | 同 `g5_a2_gates.tar.zst` |
| Drive | `g5/a0`（G2 の参照など） | 20 | 194 MB → 145 MB | 同 `g5_a0.tar.zst` |
| Drive | `g5/a1` | 209 | 75 MB → 3.3 MB | 同 `g5_a1.tar.zst` |
| Drive | `g5/a4`（A4u の EGS5 の出力：H4・H5・PDD・試し） | 291 | 1.0 GB → 175 MB | 同 `g5_a4.tar.zst` |
| 消す（Drive に送らない） | `g5/a3/runs/*/transfer`（`source.zip` を除く）と `g5/a3/runs/*/bundle` | 62 | 約 1.67 GB | ゴミ箱 |

- 各アーカイブには `<label>.sha256`（全ファイルの SHA256、親フォルダからの相対パス）と `<label>.origin`（展開先の親フォルダ）を添えた。
  圧縮の後に一時フォルダへ展開し、全件の SHA256 が一致してから使った。Drive に置いたファイルの MD5 は
  `~/.cache/chatcarlo/archive/removed_exports_20261207/g5_drive_md5.txt`。
- 消した 62 ファイルの SHA256 は `~/.cache/chatcarlo/archive/removed_exports_20261207/g5_a3_runs_transfer_bundle.sha256`。
  - `transfer/` は Colab へ送るための写しと分割で、`source.zip` 以外はどれも、実行フォルダか `bundle/` に同じ SHA256 のファイルがある
    （分割は順に連結して照合）。`source.zip`（116 KB）だけは対応する元が無いので消さず、`g5_a3_runs` に入れた。
  - 2 本の `bundle/` は `therapy_bundle_2026-11-01` と全ファイル同一（`diff -r`）。戻すときは `g5_a3_therapy_bundle_2026-11-01` を展開して
    `runs/<id>/bundle` に写す。
- 本番の治療の入口が既定で読む `g5/a3/therapy_bundle`（282 MB、`chatcarlo/gpu/therapy_inputs.py`）は**残した**。

## 戻し方

```bash
cd <Drive>/マイドライブ/chatcarlo_archive/archive
zstd -dc g5_a4.tar.zst | tar -xf - -C "$(cat g5_a4.origin)"
cd "$(cat g5_a4.origin)" && shasum -a 256 -c <Drive のパス>/g5_a4.sha256
```

| 戻す対象 | 戻すと動くもの |
|---|---|
| `g5_a2_gates` | `a2_verdict.py`・`a2_oldnew.py`（無いときは `g5_cold.need` が Drive の名前を出して止まる） |
| `g5_a0` | `a1_g2vox.py` の既定の参照（同上） |
| `g5_a4` | A4u の EGS5 の再解析、H3b（14〜15 keV の −13.9%）の調べ直し。無ければ `a4_egs.py` は EGS5 を回し直す |
| `g5_a3_runs`・`g5_a3_therapy_bundle_2026-11-01` | A3 の T4 の結果の再解析。同じ条件で `therapy_entry` を走らせると、無ければ計算し直す |
| `g5_a1` | A1 の関門の再解析 |

## 確かめたこと（2026-12-07）

- **Drive への写し**: 18 ファイル（アーカイブ・`.sha256`・`.origin` を 6 組）が Drive のサーバー側にあり、大きさはすべて手元とバイト単位で一致
  （Drive のコネクタの `fileSize`）。コネクタは MD5 を返さないので、手元の写しと元を消した後、Drive の同期フォルダから 18 ファイルを読み出して `g5_drive_md5.txt` と照合し、全件一致した（12-07）。中身の照合は、
  圧縮の直後に手元で展開した全 1,758 ファイルの SHA256 の一致まで。
- **移した後のテスト**:
  - `tests/test_gpu_g5_*.py` は移す前後とも 411 passed・skip 0。
    移す前の測定は、作り直せる転送用ファイルを先にゴミ箱へ移した後に走っている（順番の誤り。どのテストもそのファイルを読まない）。
  - 全体の `tests/` は 1149 passed・1 failed。落ちた `test_gpu_g5_a1_drivers.py::test_fake_colab_timeout_retry` は 0.7 秒の時間切れを使う試験で、
    単独では合格し、G5 だけの 2 回の通しでも合格。退避とは関係ない。
  - `prototypes/mv_electron/tests` は 1808 passed・17 skipped（skip は 12-05 と同じ既知のもの）。
- **CLI の経路**: 移したフォルダを読む `a2_verdict.py`・`a2_oldnew.py`・`a1_g2vox.py` は、無いときに Drive の名前を出して止まるようにした
  （`g5_cold.py`）。フォルダが無い状態で走らせ、`a2_verdict.py`・`a2_oldnew.py` はすぐに Drive の名前を出して止まることを確かめた（12-07）。
  `a1_g2vox.py` は参照を読む実行を走らせていない（`--help` だけ）。
- 元は `~/.Trash/g5_cold_originals_20261207/` と `~/.Trash/g5_removed_exports_20261207/` にある。展開して照合した一時の写しは
  `~/.Trash/g5_pack_verify_*`。ゴミ箱を空にするのは使用者。手元の `~/.cache/chatcarlo/archive/g5_*` は Drive と同じものなので、
  空にした後で同じくゴミ箱へ移してよい。
