# B0 実装と CPU 検証

基準コミットは `839a21e076a526eee4538ad0a1a84793f31c6e4d`。実装は B0-8 作業ツリー。
治療入力は既存の `therapy_inputs.DEFAULT_BUNDLE` から読み込んだ。
`manifest.json` の SHA-256 は `20f3e7620125085f3bf54e67a22b4a390556851c81af74d761280d961ccb9e55`。

| 条件 | 確認結果 |
|---|---|
| B0-1（D2・D3） | 種 7 の 10,000 組で現材質・物体番号・次材質が一致。境界距離の最大絶対差は 4.94×10⁻¹² cm 未満。安全距離内の 640,000 点に材質変化なし。固定境界の所属、実際の材質境界散乱後の所属と乱数消費を確認。 |
| B0-2（D1） | 60 keV と 4 MV それぞれ 1,000 履歴で、水板核と自由幾何核の両方式のイベント列、位置、向き、エネルギー、乱数消費が許容内で一致。横壁で除外した履歴は各 0。計装前後の付与・逃げ・最終乱数回数は履歴ごとに完全一致。 |
| B0-3（D4） | 混合幾何で各エネルギー・各方式 10,000 履歴。未解決エネルギーと異常終了は 0。収支残差の最大絶対値は 1.56×10⁻¹⁴ MeV 未満。履歴ごとの格子実配列＋格子外と付与の最大絶対差は 1.51×10⁻¹⁴ MeV 未満。固定陽電子の逃げでは静止質量を 1 回計上した。 |
| B0-4（D5） | 先勝ち、安全距離 2 倍、線分の点採点でそれぞれ対応する検査が失敗し、正常版は合格。種 7 の一様点は円柱と球の狭い重複部に入らなかったため、先勝ちの故障検査には両方に含まれる点 (0.5, 0, 22) cm を別途使用。 |
| B0-5（ローカル部分） | 通常・計装の両 CUDA ソースが NVRTC 向け前処理検査を通過。偽 VM で検証済みの荷物から CPU worker を起動し、8 履歴の付与 0.33410419190745066 MeV と結果受領票をハッシュ照合して回収。圧縮後 269,948,918 バイトを既存の分割・組み立て処理で 2 分割。 |
| B0-7・B0-8 | `therapy.CPU.identity`、`therapy_entry.source_hashes()`、H4 のソース固定が基準と一致。作業ツリーの追加は許可リスト内。 |

D1 の各核で Compton 9,037 件、光電 940 件、Rayleigh 537 件、対生成 4 件、静止消滅 4 件。
元の水板核を含む両核の計装は検査用の一時コピーで実施した。イベントの種類・順番と乱数回数を完全一致で照合した。
位置は絶対 10⁻¹² cm＋相対 10⁻¹²、エネルギーは相対 10⁻¹² で比較した。向きの成分には絶対 10⁻¹²＋相対 10⁻¹² を使用した。
履歴単位の記録は再現用テストで生成する。

CUDA の実ビルドと T4 の数値・時間は検証側で実施する。時間による方式選択と既存核比の判定は保留。

## テストコマンドの結果

すべて指定の `/Users/oishifamily/Projects/viveMonte/.venv/bin/python` を使用。

- `-m pytest tests/test_gpu_free_geometry.py -q` は 17 件合格。
- `-m pytest tests/ -q` は、B0-8 で未配置の `docs/validation/mv/p1/data/estar_water.html` のため収集時に停止。同じ基準の一時コピーに既存の検証入力を揃えて再実行した。525 件合格後、`test_saved_gpu_regression` で展開が進まなくなった。必要な `p7_results.tar.zst` と `p8f.tar.zst` は Drive に実体のないプレースホルダーで、ローカルキャッシュにもなかった。この 1 件を `--deselect=tests/test_gpu_g5_a2_judge.py::test_saved_gpu_regression` で除外して再実行し、1,255 件合格。
- `-m pytest prototypes/mv_electron/tests -q` は、B0-8 で同じ ESTAR 入力が見つからず収集時に停止。元ツリーにある ESTAR・EGS5 などの既存検証入力を、別の一時コピーに揃えて再実行し、1,808 件合格・17 件スキップ。スキップは既存の条件によるもので、退役済みの生バッチ表 14 件、ELSEPA の生成済み GS 表、記録済み 10 MV 実行、CuPy/GPU が各 1 件。
- `git status --porcelain` と `git diff --name-only 839a21e` を照合し、追加された 14 ファイルがすべて許可範囲内であることを確認。

## 検証側で使う起動と回収

リポジトリ直下で、治療バンドルの実パスと新しいステージ用ディレクトリを指定する。

```sh
python -m docs.validation.gpu.b.b0.launch prepare /path/to/therapy_bundle /tmp/b0-stage
```

ステージの `launch.py`、`assembler.py`、`job.json`、`parts/` を検証先 VM の同一ディレクトリへ移す。
VM 上で下のコマンドを実行すると、同一セッション内で NVRTC ビルド、小実行、受入判定後の計時を順に行う。
ビルドだけを確認する場合は `--compile-only` を追加する。偽 VM による起動・回収の確認は `--device cpu` を指定する。

```sh
nohup python /tmp/b0-stage/launch.py vm /tmp/b0-stage /tmp/b0-work > /tmp/b0-launch.log 2>&1 &
```

Colab の運用は既存の [GPU 運用ルール](../../../../../.claude/rules/chatcarlo.md) に従う。
`/tmp/b0-work/results/` を回収し、送信時の `job.json` と結果ファイルの SHA-256 を照合する。

```sh
python -m docs.validation.gpu.b.b0.launch collect /tmp/b0-stage /path/to/downloaded/results /tmp/b0-collected
```

小実行の要約は `comparison.json`、計時の要約は `timing.json`。
合否の根拠としてこれらの小さい要約を残す。3D 採点配列は worker の比較中だけ保持する。
