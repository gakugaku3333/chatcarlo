# 計画: シーンの書式を 1 つにする（入口の統一の A：受付だけまとめる）

- 状態: **implemented**（2026-12-08。Codex 実装、Claude 独立検証）。ユーザー承認 2026-12-08
- 結果: 禁止範囲の `git diff --exit-code caa2e3f` は 0。Claude の再実行で `tests/test_scene_route.py`＋`test_mv_dispatch.py` 106 passed（実計算の新旧一致 4 条件を含み skip なし）、`tests/` 1239 passed。実際の CLI で新書式・`pdd_orc`・診断の `lateral`・旧書式の `[警告]`・`-n` の拒否を確認。`prototypes/mv_electron/tests` の `test_batch_tables.py` stats4mv 7 件のエラーは本計画と無関係（12-07 の `runs/mv_water_4mv_20261024/entry` の退避で入力が欠けた。cold_storage/README.md に訂正）
- 作成者: claude
- 実装担当: codex
- 日付: 2026-12-08
- Codexレビュー: 2巡（2 巡目は「修正後に承認」: 新しい致命 0・実質 4、すべて反映。原文 `data/logs/codex_entry_review2.md`）。1 巡目（骨子と詳細を一度に。判定は差し戻し: 致命 2・実質 9・軽微 2・参考 1。原文 `data/logs/codex_entry_review1.md`。すべて反映し、判断の要る 3 点はユーザーが決定）
- 親: [G5 の計画](2026-10-29-chatcarlo-gpu-g5-unified-energy.md)（物理の組は 1 つになった）。この計画は G5 の後の「入口の統一」の前半 A。後半 B（電子輸送を自由な幾何へ広げる）は別の計画にする
- 基準の commit: `caa2e3f`（比較・禁止範囲の検査はこれを基準にする）

## 目的

物理の組は 1 つになった（`chatcarlo-photon-electron-v1`）が、使う人が書くシーンの書式は 3 つに分かれている。
診断（`geometry`・`source` の書式）、治療の水の板（`domain: therapy_mv` の `phantom`・`field_cm` の書式）、シード（`scoring: seed_ratio` の書式）。
治療の水の板も**診断の書式の骨格（`geometry` と `source` の `position`・`direction`・`field`）**で書けるようにし、書式を 1 つにそろえる。
**計算できる範囲は今と同じで、増やしも減らしもしない。** 核・束・物理の検証結果は変えない。
書式を先に固めておけば、B では「電子輸送で計算できる幾何か」の判定を外して核を差し替えるだけで済む。

## ユーザー決定（2026-12-08）

| 番号 | 論点 | 決定 |
|---|---|---|
| U1 | 治療のシーンの書き方 | **診断の書式に寄せる** |
| U2 | シードの計算 | **A では別枠のまま**。名前つきの型として今の書き方を受け付ける。自由な幾何で書けるようにするのは B |
| U3 | 古い `domain: therapy_mv` のシーン | **読めるが `[警告]`**。新しい書き方への書き換えを案内する |
| U4 | 作り分けの選び方（Codex 致命 1） | **採点の指定で選ぶ**。`tally: {kind: pdd_ocr}` を書いたら電子輸送（P7 の水の板）、書かなければ今の診断の経路。最大エネルギーだけでは選ばない（今の治療の入口は 20・60 keV でも電子輸送で計算でき、A4u の EGS5 照合はこの経路だったため） |
| U5 | 横の広さ（Codex 実質） | **`lateral: infinite` を必須**にし、位置・向きは今の表示と同じ標準の座標に固定する。書いたものと計算する板を一致させる |
| U6 | 過去の承認・途中結果（Codex 致命 2） | **再承認でよい**。治療・シードの条件ハッシュには `chatcarlo/gpu/` のソースが全部入るので、入口を直した版では承認を取り直す。過去の結果の再現はその時の commit で行う（G5 でも核を直すたびに同じ運用） |

## 0. 前提事実（2026-12-08 にリポジトリで確認。Codex が実行で再確認）

- 振り分けは `chatcarlo/__main__.py:477` の `_mv_dispatch`。YAML を覗き、`domain: therapy_mv` なら `scoring` で `seed_entry.main` か `therapy_entry.main` へ渡す。それ以外は診断の argparse（`__main__.py:545`〜）。
- 治療の水の板の検査は `chatcarlo/gpu/therapy_scene.py`。許すのは 1 つの構成だけ: 水 30 cm、`field_cm: [10, 10]`、`ssd_cm: 100`、`scoring: pdd_ocr`。
  線源は `mohan10`・`mohan4`・単色 `energy_keV` 20〜10000 keV（±0.1 keV の狭い bin に変換）・連続 bin（64 以下）。
  `run:` に `histories`（100 の倍数、`cpu_local` 20 万・`colab_t4` 2.4 億まで）・`seed`・`engine`。
- 治療の核（`t2_transport.h`）の境界計算は深さ方向だけで、**横に無限の板**。表示は `therapy_entry.geometry_json` が中心 `[0,0,15]`・60×60×30 cm の箱で描き、焦点は `[0,0,130]`、向き `[0,0,-1]`（`therapy_entry.py:27`）。
  採点は中心軸 2×2 cm と、深さ 5・10・20 cm の x・y 方向 ±20 cm（P7）で固定。
- 水の流れは `preview SCENE --out DIR` → `approve SCENE --preview DIR` → `run SCENE --out DIR`。**`--bundle` は取らず、束は既定のパスから読む**。出力は `results/dose.npz` と `results/receipt.json`（`therapy_run.py:69`）。`-n` は終了コード 2 で拒否する。
- シードの流れは `validate|preview|approve|run|analyse SCENE --bundle B --out DIR`（`approve` は `--preview`）。`validate` 以外は `--bundle` が必須。**公開の振り分け（`_mv_dispatch`）は `analyse` を拾わない**（直接 `seed_entry` を呼んだときだけ使える）。
- 治療・シードの条件ハッシュは `chatcarlo/gpu/` の該当拡張子の全ファイルを含む（`therapy_entry.py:15`、`seed_core.py:116`）。さらに旧形式の辞書全体が入るので、`100` と `100.0`、`physics` の省略と明示でも SHA が変わる（Codex が実行で確認）。
- `examples/therapy/` の 4 つのうち、`prostate_seed_7field.yaml` は**今も拒否される**（`histories_per_field: 200000` が固定値 `3571450` に合わない）。他の 3 つは通る。
- 診断の書式（`scene.py`）は検査のときに診断用の既定値を挿入する（`scene.py:125`、`286`）。診断の `preview`・`run` の `-n` には既定値 `1e5` がある。`trace`・`animate` の `-n` は軌跡の数。
- 治療の入口は 150 keV〜1 MeV も受け付けているが、その区間は未検証（`.claude/rules/chatcarlo.md:182-185`）。この扱いは A4 の計画で決める（本計画では変えない）。

## 1. 設計

### D1 振り分け（U4）

公開の CLI の受付は、YAML の印を次の順で見る。印が 2 つ以上あれば、どれとどれが混在しているかを示して止める。

| 印 | 経路 |
|---|---|
| `template: prostate_seed_7field` | シード（D6） |
| `domain: therapy_mv` | 古い書き方（D7）。今の水・シードの入口へそのまま渡し、`[警告]` を出す |
| `tally: {kind: pdd_ocr}` | 新しい書き方の水の板（D2〜D5） |
| どれも無い | 今の診断の経路（変更なし） |

`validate` から `run` まで、同じシーンは同じ経路を通る。
**打ち間違いを診断へ流さない**（Codex 2 巡目 1）: `tally` があれば、値が正確に `{kind: pdd_ocr}` でなければ場所つきで止める（`pdd_orc`・`knd` などを診断に流さない）。診断へ流れるシーンに `geometry[*].lateral` があれば、その場所を示して止める（今の `scene.py` はこのキーを黙って通すため。`scene.py` は変えず、受付で止める）。エネルギーの上限は、選んだ経路の今の検査で確かめる（診断は 150 keV 以下、水の板は今の `therapy_scene` の範囲）。

### D2 水の板の新しい書き方（U5）

受け付ける形は 1 つだけ。値はすべて固定で、違えば場所つきで止める。

```yaml
tally: {kind: pdd_ocr}
source:
  spectrum: mohan10          # mohan10 | mohan4 | 治療の連続 bin（low_keV, high_keV, weight）
  # energy_keV: 662          # 単色は spectrum の代わりにこちら（今の治療の書き方と同じ意味）
  position: [0, 0, 130]
  direction: [0, 0, -1]
  field: {shape: rect, size_cm: [10, 10], sid_cm: 100}
geometry:
  - name: water
    shape: box
    material: water
    center: [0, 0, 15]
    size_cm: [60, 60, 30]
    lateral: infinite
run: {histories: 200000, seed: 20261208, engine: cpu_local}
physics: {set: chatcarlo-photon-electron-v1}   # 省略可
```

- `field.size_cm` は焦点から 100 cm（＝入射面）での照射野。SID と SSD が同じ面になるよう位置を固定するので、両者を区別しなくてよい。
- `lateral: infinite` は水の板の形でだけ受け付け、診断の経路では受付が止める（D1）。
- 線源の書き方は今の治療と同じ（Mohan の名前・`energy_keV`・連続 bin）。診断の離散線の `spectrum: [{energy_keV, weight}]` と `kvp` は、この形では止める（暗黙に変換しない）。

### D3 許可リストの検査

翻訳の前に、新しい書き方のシーンを**全階層で**許可リストと照合する。上の例に無いキー（`detector`・`background`・回転・`mas`・`ctdi_vol_mGy`・`heel_effect`・`physics.fluorescence`・他の採点など）は場所つきで止める。
**診断の `scene.py` の検査を通した辞書から値を拾わない**（診断用の既定値が挿入されるため）。生の YAML を直接照合する。
表示（preview の HTML）と受領書には、選んだ作り分け（電子を運ぶ）と「横は無限の板として計算」を出す。

### D4 履歴数・seed・engine

水の板とシードは YAML の `run:` が必須（承認の条件ハッシュに入っているため）。公開の CLI でこれらの経路に `-n`／`--n-histories`・`--seed`・`--engine` が明示されたら、書くべき YAML のキーを示して止める。
**診断・水・シードの argparse は経路ごとに分けたままにする**（共通にすると、診断の `-n` の既定値 `1e5` で、明示の指定と区別できなくなる）。診断の `trace`・`animate`・Colab の `approve DIR` は変えない。

### D5 翻訳と条件ハッシュ（U6）

新しい書き方を、今の `therapy_scene.validate` が受け付ける古い形の辞書へ**一方向に 1 回だけ**翻訳する。条件の生成・承認・実行は今の関数をそのまま使う。
翻訳後の辞書は、同じシーンを古い書き方で書いた例と**キー・値・型まで同一**にする（`100` を `100.0` にしない、`physics` を省略した例とは省略して比べる）。
この形にすれば、**同じ版・同じ束で、同じ型と値の辞書に翻訳される新旧の入力**なら条件ハッシュが一致する。版をまたいだ一致は求めない（U6）。
**新旧をまたぐ承認・実行**（古い書き方で `preview`、新しい書き方で `approve`・`run` など）では、今の照合は辞書の比較なので `100` と `100.0` の違いを通してしまう（Codex 2 巡目 2。実行で確認済み）。受付は、`approve`・`run` の前に、生成記録に保存された条件の SHA と、今のシーンから作った条件の SHA を照合し、違えば止める。照合は受付の中で行い、`contracts.py` は変えない。

### D6 シード（U2）

`template: prostate_seed_7field` を書いたシーンは、`template` を取り除き、`domain: therapy_mv` と `scoring: seed_ratio` を補って、残りをそのまま今の `seed_scene` の検査へ渡す。
`template` と `domain`・`scoring`・`geometry` の混在、知らない型の名前は止める。
公開の CLI のシードの引数は今と同じ（`--bundle`・`--out`・`--preview`）。**`--bundle` などの引数をシーンのパスより前に置いても動く**ようにし（今の手探りの解析は `--bundle` を値つきと認識しない）、テストする。
`analyse` を公開の CLI に足すことはしない（スコープ外。直接の入口の動作は変えない）。

### D7 古い書き方（U3）

`domain: therapy_mv` を見たら、新しい書き方の例を添えた `[警告]` を標準エラーに出し、今までどおり処理する。
今通る 3 つの例は今と同じ結果、今拒否される `prostate_seed_7field.yaml` は今と同じ理由で拒否される。
**移行の手順**（Codex 2 巡目 4）: 版が変わると、古いフォルダの承認は生成時のソースハッシュとの照合で止まり、同じフォルダでの `preview` のやり直しも上書きの拒否で止まる。再承認は**新しい出力先で `preview` → `approve` → `run`** と README・rules に書く。

## 対象範囲

- 変更してよい:
  - `chatcarlo/__main__.py`（振り分け）
  - 新しい受付のモジュール 1 つ（`chatcarlo/gpu/scene_route.py`。U6 により `gpu/` の中でよい）
  - `chatcarlo/gpu/therapy_entry.py`・`seed_entry.py` の引数の受け取りと、表示・受領書の注記（条件の生成・承認・実行の中身は変えない）
  - `examples/therapy/`（新しい書き方の例を足す。古い 4 つは残す）
  - `tests/` の新しいテスト（`tests/test_scene_route.py`）と、振り分けの既存テスト（`tests/test_mv_dispatch.py`）の更新
  - 文書: `README.md`・`CLAUDE.md`・`.claude/rules/chatcarlo.md`（入口の表）・`.claude/rules/mv.md`（旧入口の説明）、`.claude/skills/vive-interview`（段階 2・3 の表）・`vive-check` の入口の案内
- 変更禁止: `chatcarlo/gpu/*.h`、`therapy.py`・`therapy_cuda.py`・`therapy_run.py`・`seed_core.py`・`seed_cuda.py`・`seed_run.py`・`seed_condition.py`・`contracts.py` の計算と照合、`physics_sets.py`、
  `therapy_scene.validate` と `seed_scene` の許す範囲、`chatcarlo/scene.py` の診断の検査（未知のキー `lateral` の扱いは今のまま止まる）、`prototypes/`、`docs/validation/`、封印済みの束

## 受入条件

- [ ] **新旧の水の一致**: 封印済みの水の束と C++ コンパイラがある環境で、新しい書き方の水のシーンと、同じ値の古い書き方のシーン（`engine: cpu_local`、履歴数・seed を同じにした写し）を、同じ版・同じ束・別々の出力先で `preview`→`approve`→`run` し、
      条件ハッシュ・`results/dose.npz` の全配列（`field_MeV`・`absorbed_dose_Gy` ほか）が一致し、**全バッチ `results/batch_*.json` の `observed`**（実際の起動で観測した `seed`・`start`・`count`・照射野・SSD・入力配列のダイジェスト）がバッチごとに一致する。最終の `results/receipt.json` は物理の組・単位・正規化・追加した注記の確認に使う（Codex 2 巡目 3）。mohan10・mohan4・単色 60 keV・連続 bin（150 keV をまたぐもの）の 4 つで確かめる
- [ ] 束の無い環境では、既存の合成 fixture（`tests/test_gpu_g5_a3_contracts.py`）で、公開の CLI から生成・承認・実行・回収の契約が新しい書き方でも通ることを確かめる（偽の VM を使う）
- [ ] **診断が変わらない**: 基準の commit `caa2e3f` と、`examples/chest_room.yaml`・`water_phantom_pdd_ocr.yaml` で、`validate` のメッセージ・`preview` の HTML が同じパス名でバイト一致し、固定 seed の `run`（NumPy、`--dose-grid`）の配列が一致する。GPU の CPU 双子・Colab の承認フォルダ・`trace`・`animate`・`plot --scene` も今と同じ経路を通る（時刻などの揺れる欄は比較から除く）
- [ ] **止まるべきものが止まる**（場所つき）: 印の混在、`lateral` 欠落、座標・向き・照射野・SID・厚さ・横の寸法の 1 つだけ違うもの、水以外・箱 2 つ以上・円柱・球、`cone`・`parallel`、診断の離散線・`kvp`、許可リストに無いキー、`run:` の欠落、`-n`・`--seed`・`--engine` の明示、
      `physics.set` の古い名前・知らない名前、治療の範囲外（19.9・10000.1 keV、不連続・65 bin、空・非数・非有限）
- [ ] 通るべきものが通る: 治療の単色 20 keV・10000 keV、150 keV をまたぐ連続 bin。診断の単色 150 keV は診断の経路で通り、150.0001 keV は今と同じ理由で止まる
- [ ] `tally` の打ち間違い（`pdd_orc`・`knd`）と、診断のシーンの `lateral` が場所つきで止まる
- [ ] 承認の負例: 承認なしの `run`、`preview` の後に seed・線源・束を変えた `run`、新旧をまたぐ組で数値の型だけ変えたもの（`100` と `100.0`）が SHA の照合で止まること、古い書き方で `preview` して新しい書き方で `approve`・`run`（同じ条件なら通る、違えば止まる。どちらになるかをテストで固定する）
- [ ] 古い書き方の 3 例は `[警告]` を出して今と同じ条件ハッシュで処理され、`prostate_seed_7field.yaml` は今と同じ理由で拒否される
- [ ] シードの名前つきの型で書いたシーンの条件ハッシュが、同じ版で `prostate_seed_7field_g5_a2b.yaml` と一致する。引数をシーンより前に置いても動く。公開の CLI から既存の偽の VM の試験（`tests/test_gpu_g5_a2b.py`）につなぎ、生成・承認・実行・回収が通る
- [ ] 表示の HTML と受領書に、作り分け（電子を運ぶ）と「横は無限の板として計算」が出る
- [ ] 文書の同期: README・CLAUDE.md・rules 2 つの入口の説明と、vive-interview・vive-check の案内が新しい書き方になっている
- [ ] 禁止範囲: 下のテストコマンドの `git diff --exit-code` が 0 で、禁止範囲に新しい未追跡ファイルが無い

## テストコマンド

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest prototypes/mv_electron/tests -q
.venv/bin/python -m pytest tests/test_scene_route.py tests/test_mv_dispatch.py -q
git diff --exit-code caa2e3f -- 'chatcarlo/gpu/*.h' chatcarlo/gpu/therapy.py chatcarlo/gpu/therapy_cuda.py chatcarlo/gpu/therapy_run.py \
  chatcarlo/gpu/seed_core.py chatcarlo/gpu/seed_cuda.py chatcarlo/gpu/seed_run.py chatcarlo/gpu/seed_condition.py chatcarlo/gpu/contracts.py \
  chatcarlo/gpu/physics_sets.py chatcarlo/gpu/therapy_scene.py chatcarlo/gpu/seed_scene.py chatcarlo/scene.py prototypes docs/validation
git status --short -- prototypes docs/validation chatcarlo/gpu   # 禁止範囲に未追跡ファイルが無いこと（scene_route.py だけは可）
```

## 実装方針

- 受付は薄く保つ。検査は経路ごとに今あるものを使い、新しく書くのは「印の判定」「水の板の許可リスト」「古い形への翻訳」「シードの型の付け替え」の 4 つだけ。
- 許可リストは通るものを列挙する。止めるものを列挙しない。
- 失敗は診断の `SceneError` と同じ形（`geometry[0].lateral: ...` のような場所つき）で返し、AI が直せるようにする。

## 段階の終わりのデータの扱い

新しい計算は `cpu_local` の少ない履歴数の試験だけで、出力はテストの一時フォルダに置いて消す。T4 は使わない。

| 出力（場所） | 分類 | 理由 | 復元が要る作業 |
|---|---|---|---|
| pytest の一時出力 | 消す | 試験の中で作り直せる | なし |

## 書かなかったこと（スコープ外）

- 電子輸送を自由な幾何（箱・円柱・球、ボクセル採点）で動かすこと（統一の B）。B では U4 の選び方（採点の指定）も決め直す
- 150 keV〜1 MeV の扱いと検証（A4 の計画）
- シードの幾何を診断の書式で書けるようにすること（楕円の円柱・多門の線源。B）
- 治療の構成（SSD・照射野・厚さ・位置）を今より広げること
- シードの `analyse` を公開の CLI に足すこと

## 見送り（頻度×深刻さが閾値未満）

- `therapy_entry.py` の先頭の docstring に残る「prototype entry」の表記（1×1）。
