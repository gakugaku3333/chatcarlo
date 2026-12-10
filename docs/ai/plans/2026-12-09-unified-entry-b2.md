# 計画: 入口の統一 B2（自由な形の幾何の電子輸送を YAML・CLI から使い、dose.npz に Gy で出す）

- 状態: implemented（2026-12-09 ユーザー承認、Codex 実装。2026-12-10 A7 を T4 で合格、結果は docs/validation/gpu/b/b2/RESULTS.md）
- Codexレビュー: 2巡（骨子: 致命 2・実質 6、詳細: 致命 0・実質 11・軽微 1。すべて採用、末尾の表）
- 規模: 重（単位の換算・データの完全性・承認の契約）
- 親: [B の計画](2026-12-08-unified-entry-b/plan.md)、[B1](2026-12-09-unified-entry-b1.md)（核は P7 C・60 keV PDD・混合の幾何で合格）

## 目的（答える問い）

B2 は B1 で照合した核を、**核に手を入れずに**公開の CLI につなぐ回帰の段階です。輸送の物理は検証しません（根拠は B1）。

1. YAML の 1 シーンを共通の翻訳で `free.Scene`・`free.Grid`・スペクトルにし、`validate`・`preview`・`approve`・`run` が同じ封印条件で通るか。
2. `dose.npz` は核の MeV を、ユーザーが決めた質量で Gy/history に換算するか。その換算は独立に再計算でき、既存の `plot`・3D 表示で開けるか。
3. 手元の CPU と Colab T4 で、承認した条件と実際の起動引数が一致したことを、受領票で確かめられるか。

## ユーザー決定（2026-12-09）

- U1: 背景は束の 4 材質（水・肺・骨・鉛）のどれかを明示する。世界の箱の外は真空とする。空気は別の段階（B3 候補）で扱う。
- U2: Gy に換算するときの質量は、ボクセル内の部分点（各軸 4 点、計 64 点）で材質の割合を求め、Σ ρ·割合·体積 とする。
- U3: 格子は粗くてよい。計算量と回収量を無駄にしない大きさで検証する（検証の格子は 1 cm）。
- 方向性（12-08）: 電子輸送は `physics.specialization: electron-transport` の明示で選ぶ。未指定で 150 keV を超えたらエラー。

## 0. 前提事実（2026-12-09 に確認し、Codex が 2 巡で再確認）

- E1: 振り分けは `chatcarlo/__main__.py:514-544` の `scene_route.classify`。
  - 印は `template`・`domain: therapy_mv`・`tally` の 3 つで、無印は診断。
  - `plot --scene` は治療の経路を拒否する（`:498`）。
  - `plot_dose_npz` は内部で診断の `load_scene` を呼ぶ（`plotting.py:190`）。
- E2: 150 keV の上限は、診断の `source.spectrum[].energy_keV` の分岐にある（`scene.py:83-87`）。診断の `physics` には `specialization` の許可が無い。
- E3: 核の入口は `free.Scene`（`free/__init__.py:61-83`）。
  - 世界は、背景の材質と密度の box。
  - `source` は 7 個（xyz、z 軸の ±1、照射野の半幅 2 つ、SSD）。
  - 1 材質に密度は 1 つ。円柱と球は半径が 1 つ。
  - `CPU.run` の既定は `method=1` で、B1 は `method=2`。
  - `free.mixed()` は骨の円柱・肺の球・水の箱（中心 (0,0,8)、10×10×4 cm）の 3 物体。
- E4: 採点格子 `free.Grid(low,width,shape)` のボクセルは立方体で、値は MeV。
  - 添字は C 順（`grid.h:15`）。
  - `free.CPU/CUDA.run` は観測の記録を返さない。
  - 履歴ごとの `ledger`（7 列）と `counts`（5 列、`[:,4]` は横の壁から出た履歴）は返す。出力は格子を除いて 1 履歴 104 バイト。
  - CPU 側の呼び出しはインスタンスの `run_native`、CUDA 側は `kernel`（`:217`・`:258`）。
- E5: 密度は、同じ名前でも経路によって違う。
  - 診断の肺は 1.05。
  - 束は、肺 0.26・水 1.0・骨 1.85・鉛 11.35（`docs/validation/mv/p8a/checks.json`、`lead_pegs_stopping.json`）。
- E6: `therapy_entry.source_hashes()` と `therapy_colab.build()` は `chatcarlo/gpu/` の直下だけを並べ、`free/` を含まない。水の板の Colab は、CLI が戻る前に VM を止める（`therapy_colab.py:148`）。
- E7: `dose3d._build` は外接箱の各側に 50 cm を足して格子を作り直す。
  - 統計のキー 3 つは、揃うか無いかのどちらか。
  - `near_source_air` は、材質が空気かではなく「背景と同じ材質か」を見る。
  - 既定の量は `h10`。
- E8: `tests/test_gpu_nvrtc_macros.py` の `modules()` は `free/gpu.cu` を含まない。
- E9: 水の板の実行の契約は `therapy_run.py`。
  - 100 バッチに分け、各バッチの `batch_NNN.npz` と受領票（同一性・SHA256・観測）を書く。
  - 保存のときと読み直すときに健全性を検査する。
  - `gates.json` を残し、最後に `dose.npz` と `receipt.json` を書く。
- E10: スペクトルの関数には次の制約がある。
  - `therapy_scene.spectrum_arrays()` は、`spectrum` と `energy_keV` の併記を拒否しない。
  - 重みが `1e308` の bin を 2 つ並べると総和があふれ、最初の bin が消える（Codex が再現）。
  - `therapy_scene.validate` は水の板専用の書式。

## 1. 設計

### D1 印と振り分け

- 無印のシーンに `physics.specialization: electron-transport` があれば、新しい経路 `free` に振り分ける。この判定は `scene_route.classify` に足す。`scene.py` は変えない。
- `template`・`tally`・`domain` と同時に書いたら止める。
- 値の誤記も止める。

### D2 書き方（許可リスト。それ以外のキーは場所つきで止める）

```yaml
physics: {set: chatcarlo-photon-electron-v1, specialization: electron-transport}
background: water                                # 水・肺・骨・鉛（必須）
world: {center: [0,0,20], size_cm: [60,60,40]}   # 背景の材質の箱。外は真空
geometry:                                        # 後勝ち。box / cylinder / sphere。rotation・density は不可
  - {name: bone, shape: cylinder, material: bone, center: [3,0,20], radius_cm: 3, height_cm: 20, axis: z}
  - {name: lung, shape: sphere, material: lung, center: [-4,0,22], radius_cm: 5}
  - {name: block, shape: box, material: water, center: [0,0,8], size_cm: [10,10,4]}
source:
  spectrum: mohan4             # mohan10 | mohan4 | 連続 bin。単色は energy_keV（spectrum と排他）
  position: [0,0,140]
  direction: [0,0,-1]          # [0,0,±1] だけ
  field: {shape: rect, size_cm: [10,10], sid_cm: 100}
dose_grid: {resolution_cm: 1.0}   # 0.5 以上。範囲は world の箱
run: {histories: 1000000, seed: 2026120931, engine: colab}   # cpu_local | colab
```

- 物体: 世界の箱の内側に収まるものだけ受け付ける。
- 格子:
  - world の各辺が `resolution_cm` で割り切れること（相対 1e-9 で整数）。
  - ボクセルは 25 万個以下。
- 履歴数:
  - 正の整数（真偽値と浮動小数は不可）で、100 の倍数。
  - 上限は `cpu_local` が 1,000 万、`colab` が 1 億（1 バッチ 100 万で、履歴ごとの出力は約 104 MB）。
- 種: `uint64` の範囲内。
- 密度: YAML には書かせず、材質名から E5 の束の値に固定する。肺が 0.26（診断の 1.05 と違う）であることを、`validate` の出力と承認画面に書く。
- スペクトル: B2 側で `spectrum` と `energy_keV` の排他を検査し、`therapy_scene.spectrum_arrays` だけを使う。
  - bin の重みは、正規化の前に最大値で割る。
  - 正の重みの bin には、累積分布の正の増分があることを確かめる。
  - 累積分布は、有限・単調で、最後が 1 であることを確かめる。
- `-n`・`--seed`・`--engine` は `reject_run_overrides` で止める。

### D3 翻訳・条件・CLI

- 翻訳: `chatcarlo/gpu/free_entry.py` の 1 関数だけが行い、各コマンドはそれを呼ぶ。
- 条件（承認で封印する中身）:
  - 書式名 `chatcarlo-b2-free-entry-v1` と元の YAML
  - 翻訳後の `solids`・`rho`・`source`・物体の順・背景
  - スペクトルの `edges`・`cum`（配列のハッシュ）、`Grid.pack()`、`method=2`
  - 履歴数・種・engine・バッチの割付（100 等分）
  - 密度表と質量の方式（`subsample-4x4x4`）
  - 束の manifest
  - ソースのハッシュ（`free/` 以下の `.py`・`.h`・`.cpp`・`.cu` を含める）
- 表示用の識別子 `display_sha256`: 翻訳後の幾何（世界・物体と順・背景・密度）と格子から作る。`run:` は含めない。npz と表示の照合に使う。
- CLI: 水の板と同じ形にする。
  - `preview SCENE --out DIR` → `approve SCENE --preview DIR` → `run SCENE --out DIR`
  - 束は既定のパス（`therapy_inputs.DEFAULT_BUNDLE`）から読む。
  - `plot` と `preview --dose` は束も承認も要らない（npz の `display_sha256` と YAML の翻訳だけを照合する）。

### D4 実行・観測・健全性・回収

- 共通化: バッチの識別情報、健全性検査、npz と受領票の確定、読み直しは、CPU と VM で同じ関数にする。違いは、CPU・CUDA の呼び出しと観測、それに転送だけ。B1 の worker は、検査の式を参照するだけにとどめる。
- 観測: インスタンスの `run_native`（CPU）と `kernel`（CUDA）を包み、核の外で記録する。
  - 記録する値: 種・開始・件数・`method`・`maxsteps`・物体数・背景 ID・スペクトル区間数、`injected`/`ids` が無効であること。
  - 配列の中身のハッシュも記録する（`solids`・`rho`・`source`・`edges`・`cum`・`Grid.pack()`・表の配列）。CPU はポインタの先、CUDA は渡したデバイス配列を読む。読む前に、件数と配列長が合うことを確かめる。
  - ビルド: 展開したソースの SHA256・フラグ・デバイス名を記録する。CPU は新しい作業ディレクトリでビルドする（既存バイナリの使い回しで証拠をぼかさない）。
  - 照合: 条件から作った期待値と起動の直前に照合し、合わなければ実行せず、バッチも保存しない。
- 健全性: 保存の前に、全履歴の `ledger`・`counts` で次を検査する。
  - 非有限な値が無い。
  - 未解決・打ち切りの履歴が 0。
  - 履歴ごとの収支の残差が 1e-9 MeV 以下。
  - バッチの格子の収支（格子内＋格子外−付与の合計）が 1e-9 × 付与の合計以下。
  - 横の壁から出た履歴の数（`counts[:,4]`）を記録する。

  検査の要約はバッチの受領票に封印する。`ledger` と `counts` は保存しない。
- 読み直し: 次を照合する。
  - SHA、バッチの識別、観測
  - 格子の形・非負・有限
  - 格子の内外の合計
  - 封印した要約
- 関門: 本番の前に 1 回、1,000 履歴で上の検査を通し、`gates.json` に条件 SHA と結果を書く。
- 再開:
  - 条件と関門が一致し、照合を通った組（npz と受領票の両方）だけを採る。
  - 片方だけのバッチは計算し直す。
  - 組が揃っていて SHA か条件が違うものは止める。
- Colab:
  - 使う部品: `colab_driver` の分割・再組立・ハッシュ照合と、`therapy_colab.Client`（再試行・時間の上限）。
  - 梱包は、`free/` を含む B2 用のものを作る。
  - 10 分ごとに確認と回収を行い、最後に `colab stop` する。
  - A7 の直接照合のスクリプトは、同じ VM で止める前に実行する。照合の結果と時刻を回収してから止める。失敗しても、回収を試みてから止める。
- 集約: バッチの番号順に 1 回ずつ読み、和・二乗和・寄与の回数を足していく（100 個の格子を積み上げない）。R は既存の `tally` の定義で求める。

### D5 Gy の換算（U2）

- 質量は次の式で求める。部分点のオフセットごとに材質を判定して足す（全セル×64 点の座標を一度に持たない）。

  `mass_g[v] = Σ_{64 点} ρ(その点の材質)·V/64`

  - 点はボクセル内の (i+0.5)/4（各軸）。
  - 材質は後勝ちで判定する。
- 線量は次の式で求める。

  `dose_per_history_Gy = energy_MeV × 1.602176634e-10 / mass_g / N`

  - D2 により、質量 0 のボクセルは無い。
  - 質量 0 か非有限な値が出たら、集約をエラーにする。
- `N`: 承認済みの YAML と、照合済みの受領票の件数合計が一致すること。

### D6 dose.npz と表示

- `dose.npz` のキー:
  - `origin_cm`・`shape`・`voxel_size_cm`
  - `dose_per_history_Gy`・`rel_err_dose`・`n_batches`・`n_batches_hit`
  - `energy_MeV`・`mass_g`・`n_histories`
  - `condition_sha256`・`display_sha256`・`physics_set`
  - `quantities`（量・単位・正規化・質量の方式・密度表）

  H*(10) のキーは無い。
- 3D 表示:
  - `dose3d` に入口を 1 つ足す。この入口は、明示した格子から既存の描画用格子を直接作り、npz の原点・幅・形と照合する。
  - B2 では、空気のマスクとその注記を無効にする。
  - 診断の呼び方は変えない。
- 表示用のアダプタ: D3 の翻訳から、世界・物体・線源の表示名を作る。スペクトルは、`mohan4` などの名前・単色・bin の範囲で示す。
- `preview SCENE --dose X.npz`: 量の指定が無いときと `--quantity h10` のときは、「この経路は吸収線量だけ。`--quantity dose` を指定」と示して止める。
- `plot`:
  - `plot X.npz --quantity dose` はそのまま読める。
  - `plot X.npz --scene SCENE` は `free` の経路でも受け付ける。`plotting.plot_dose_npz` に、作成済みの `Geometry` を渡す引数を 1 つ足して描く。
  - 採点が全部 0 のときは、既存どおり描かない。

## 2. 受入条件（事前登録）

- [ ] A1 翻訳
  - B1 の混合の幾何（3 物体）を D2 の形で書いた YAML が、`free.mixed()` と `solids`・`rho`・`source` でバイト一致する。
  - 生成・承認・実行で、封印した条件が一致する。
  - 承認画面に、世界・線源・格子・肺の密度 0.26 が出る。
- [ ] A2 CLI と API: 承認前に、1 万履歴（100 履歴×100 バッチ）のテスト用 YAML を 1 cm・`cpu_local` で作って走らせる。
  - 照合の対象: 全 100 バッチの格子（`float64`、C 順、形 (60,60,40)）、格子外の合計、付与の合計。後の 2 つは、同じ順と dtype で和をとる。
  - 照合の相手: テスト内で数値を手で書いて組んだ `free.Scene`・`free.Grid` と、検証済みの同じ入力で呼んだ `CPU.run(method=2)`（同じ種・開始・件数）。直接経路は、翻訳・条件・集約を呼ばない。
  - 判定: バイト一致。
- [ ] A3 Gy（独立の検証）
  - 独立性: 検証のコードは、製品の翻訳・点の所属・換算の関数を呼ばない。YAML・E5 の密度表・封印済みのバッチを直接読む。
  - 照合: `energy_MeV`・`mass_g`・`dose_per_history_Gy` を別々に照合する（相対 1e-12。整数は完全一致、0 は 0、NaN は位置の一致）。
  - 固定値:
    - 換算の関数の単体: 1 cm³ の水、付与 1 MeV、10 履歴 → `1.602176634e-11 Gy/history`。
    - 骨と水が半分ずつの 1 cm³ → `1.425 g`。
    - 水のセルの左半分に、同じ形の骨と肺を重ねる → 骨が後なら `1.425 g`、肺が後なら `0.630 g`。
    - 軸の順: 原点 (10,20,30)・形 (2,3,4)・幅 1 cm で、セル (1,2,3)（中心 (11.5,22.5,33.5)、C 順で 23 番目）にだけ既知の付与を入れる。
  - R: 等件数のバッチ値の標本標準偏差と平均から、独立に計算する。寄与が 0 のときは `R=NaN`。寄与 1 の場合と、全バッチが同じ値の場合も試す。
  - A2 の実行: 全要素と、`n_batches_hit` を独立に計算し直して一致させる。
- [ ] A4 表示
  - `plot X.npz --quantity dose` と `plot X.npz --scene SCENE` が PNG を作る。`--scene` 付きでは、異なる材質が交わる指定の断面で輪郭が出る。
  - `preview SCENE --dose X.npz --quantity dose` の HTML で、次を確かめる。
    - 格子の寸法が npz と一致する。
    - 埋め込んだセルの数が、ゼロ・表示の下限・間引きを踏まえた期待値と一致する。
    - 既知の非ゼロのセルの座標と値が正しい。
  - 幅だけが違う npz と、材質の順だけが違う npz（`display_sha256` が違う）は止まる。
  - 量の指定が無いときと `h10` のときは、D6 の文言で止まる。
- [ ] A5 拒否（場所つきで止まり、ネイティブを起動しない）
  - 未知のキー、空気の背景、`density` の記入、世界からはみ出す物体
  - z 軸以外の方向、cone・parallel の照射野、rotation・detector・mas・kvp
  - 割り切れない格子、ボクセル数の超過
  - 履歴数: 100 の倍数でない、負、浮動小数、真偽値、上限ちょうど（通る）と次の 100 履歴（止まる）
  - `uint64` の範囲外の種
  - `spectrum` と `energy_keV` の併記、`1e308` の bin 2 つ（最大値で割れば通る）
  - specialization を外した単色 150 keV 超・Mohan・連続 bin、specialization の誤記
  - `tally`・`template`・`domain` との混在

  正例として、印付きの単色・連続 bin・Mohan が通ることも固定する。
- [ ] A6 承認と観測の契約（偽の VM を含む）
  - 次の場合に止まる。
    - 未承認の `run`
    - 承認後の YAML の変更
    - HTML・束・受領票の改変
    - 承認済みのバッチの欠落・入れ替え
    - 組が揃っていて SHA が違うバッチ
  - 片方だけのバッチは、計算し直される。
  - 承認データを固定したまま、観測ラッパーの手前で実際の引数（種・`method`・格子の 1 値）を差し替えると、実行の前に止まり、バッチは保存されない。
  - 偽の VM で、生成・承認・梱包（`free/` を含む）・中断・再開・回収が通る。
  - 直接照合の記録を回収する前に止めないこと、失敗のときも回収を試みて止めることを確かめる。
- [ ] A7 T4（実機、1 セッション）: 混合の YAML（mohan4・1 cm・100 万履歴）を、公開の CLI から Colab で走らせる。同じ VM で止める前に、独立に組んだ同じシーン・格子・スペクトルで `free.CUDA.run(method=2)` を直接呼ぶ。対象はバッチ 0・49・99 で、同じ種・開始・件数を使う。
  - 先に一致させるもの: GPU の型・展開ソースの SHA・束の SHA。
  - 履歴ごとの `outside`・`ledger`・`counts` の全列: 完全一致。
  - 格子（基準は直接実行の側）:
    - 要素ごとの最大差 ≤ 1e-9 × Σgrid_ref（基準が 0 のセルにも同じ上限を使う）。
    - Σ|Δ| / Σgrid_ref ≤ 1e-9。
  - 閾値の確認: 本番の前に、同じ構成でバッチ 0 を 2 回直接実行する smoke を行う。2 回の差が 1e-10 を超えたら、本番に進まず相談する（閾値は本番を見てから動かさない）。
  - 記録: 回収量と VM の秒数を、ジョブのファイルから取る。
- [ ] A8 変えないもの
  - `git diff --exit-code 75dd7c5 -- chatcarlo/gpu/free docs/validation/gpu/b/b1` が終了コード 0（差分なし）。
  - `git status --porcelain` の未追跡・変更ファイルが、対象範囲の許可リストに入っている。
  - NVRTC の前処理検査に、`free.source_text` と `free.cuda_options` の標準・観測の 2 ビルドを足して通る。
- [ ] A9 文書（同じ変更で直す）
  - `.claude/rules/chatcarlo.md`（入口の表、自由な形の幾何の節の「CLI から使えない」）
  - `CLAUDE.md` の入口の段落、README
  - `vive-interview` の段階 2・3 の表、`vive-check` の治療の経路の案内
  - `examples/therapy/free_mixed.yaml`（新規。A1 の YAML）

## 3. 対象範囲

- 新規:
  - `chatcarlo/gpu/free_entry.py`（翻訳・条件・CLI・実行・健全性・集約・Gy）
  - `chatcarlo/gpu/free_colab.py`（梱包と VM の worker）
  - `tests/test_free_entry.py`
  - `examples/therapy/free_mixed.yaml`
  - `docs/validation/gpu/b/b2/`（A7 の直接照合のスクリプト・記録・RESULTS）
- 変更可:
  - `chatcarlo/gpu/scene_route.py`（振り分け）
  - `chatcarlo/__main__.py`（`free` の経路、`plot --scene`、`preview --dose` の分岐）
  - `chatcarlo/dose3d.py`（明示した格子の入口と、空気のマスクを切る引数の追加だけ）
  - `chatcarlo/plotting.py`（`Geometry` を渡す引数の追加だけ）
  - `tests/test_gpu_nvrtc_macros.py`（対象の追加だけ）
  - A9 の文書
- 変更禁止:
  - `chatcarlo/gpu/free/` の全ファイル、B1 のフォルダ
  - `therapy_*.py`・`seed_*.py`・`colab_driver.py`・`contracts.py`（呼ぶだけ）
  - `scene.py`・`transport.py`

## 4. テストコマンド

```bash
.venv/bin/python -m pytest tests/test_free_entry.py tests/test_gpu_nvrtc_macros.py -q
.venv/bin/python -m pytest tests/ -q --deselect=tests/test_gpu_g5_a2_judge.py::test_saved_gpu_regression
.venv/bin/python -m pytest docs/validation/gpu/b/b1/test_b1.py -q
git diff --exit-code 75dd7c5 -- chatcarlo/gpu/free docs/validation/gpu/b/b1
git status --porcelain
```

`--deselect` は、そのテストのアーカイブが手元に無い場合に限る（B1 と同じ理由）。除外したことは結果に書く。

## 5. 実施の順

1. Codex が実装し、手元で A1〜A6・A8・A9 を確かめる。
2. Claude が独立に検証する。
   - テストを再実行し、差分の範囲を確かめる。
   - 実際の CLI で、1 万履歴のテスト用 YAML を `validate`→`preview`→`approve`→`run`（`cpu_local`）→`plot`・3D 表示の順に通す。
3. T4 は Claude が `/colab-gpu` の決まりで 1 セッション回す。
   1. コンパイルだけの smoke
   2. A7 の閾値の smoke
   3. A7 の本番と、止める前の直接照合

## 6. 停止条件

- 核のソースを変えないと実現できないと分かったら、止めて相談する。
- A2 がバイト一致しなければ、原因を特定するまで T4 に進まない。
- A7 の smoke か本番で許容を超えたら、許容を広げずに止めて相談する。

## 7. 段階の終わりのデータの扱い

| 出力 | 置き場 |
|---|---|
| A7 の受領票・照合の JSON・時間 | リポジトリ `docs/validation/gpu/b/b2/` |
| A7 の `dose.npz`（非圧縮で約 5 MB、`savez_compressed`） | リポジトリ |
| A7 の 100 バッチ（約 115 MB） | Drive |
| 手元の試しの実行・ビルド | 使い終わりにゴミ箱へ |

## 8. スコープ外

- 空気の背景（B3 候補）
- 物体の回転、z 軸以外の線源方向、cone・parallel の照射野
- H*(10)、`trace`・`animate`
- シードを自由な形で書くこと
- 10 MV や B1 以外の幾何での物理の検証（B2 は接続の回帰で、物理の根拠は B1）
- 薄い構造で 64 点の近似がどこまで正確か

## Codex の指摘への対応

| 巡 | # | 分類 | 対応 |
|---|---|---|---|
| 1 | 1 | 致命 | 採用。B1 の領域との照合をやめ、同じ T4 で CLI と直接の呼び出しを照合（A7） |
| 1 | 2 | 致命 | 採用。明示した格子を受ける入口（D6） |
| 1 | 3〜8 | 実質 | 採用。独立の検証、観測の照合、全バッチの健全性、`free/` の梱包、表示のアダプタ、A1・A5 の拡充 |
| 2 | 1 | 実質 | 採用。`plotting.py` に `Geometry` の引数、輪郭の確認（D6、A4） |
| 2 | 2 | 実質 | 採用。格子の直接構築、空気のマスクを切る、HTML の格子寸法と埋め込み数を確認、`display_sha256`（D3、D6、A4） |
| 2 | 3 | 実質 | 採用。インスタンスの `run_native`・`kernel` を包み、観測する項目を列挙、新しいビルドの場所、実行前に拒否（D4、A6） |
| 2 | 4 | 実質 | 採用。保存前の全履歴の検査と要約の封印、読み直しの照合、関門の中身、再開の 2 つの場合（D4、A6） |
| 2 | 5 | 実質 | 採用。照合する配列と dtype を明記、承認前に作る 1 万履歴の YAML（A2） |
| 2 | 6 | 実質 | 採用。3 量を別々に照合、後勝ち・軸の固定値、R の場合分け（A3） |
| 2 | 7 | 実質 | 採用。総絶対差の判定、履歴ごとの出力は完全一致、本番の前の smoke で閾値を確認（A7） |
| 2 | 8 | 実質 | 採用。直接照合は VM を止める前（D4、A6、§5） |
| 2 | 9 | 実質 | 採用。履歴数の上限と型、種の範囲（D2、A5） |
| 2 | 10 | 実質 | 採用。排他は B2 で検査、最大値で割る、正の増分、正例（D2、A5） |
| 2 | 11 | 実質 | 採用。CLI の引数と束、拒否の場合を追加、A1 を測れる形に（D3、A1、A6） |
| 2 | 12 | 軽微 | 採用。`free/` と B1 を丸ごと比較、`git status`、`--deselect` の明記 |
| 2 | 登録候補 | 軽微 | `dose.npz` の大きさを訂正（§7） |

## 実装後の追補（2026-12-10、ユーザー承認）

- B0 の固定テスト `tests/test_gpu_free_geometry.py::test_b07_source_hashes_and_h4_pins` は、`chatcarlo/gpu/` の全ファイルが B0 時点とバイト一致することを求めていた。本計画で足した `free_entry.py`・`free_colab.py` と、変えた `scene_route.py` だけを名前で許す形に直した。他のファイルの一致は引き続き検査する。
- A7 の 1 回目（2026-12-10）の出力は §7 に反して消えたため、A7 を T4 で回し直し、§7 のとおりに残した（記録は RESULTS）。
- 全テストの前に空き容量を確かめる `tests/conftest.py` の `pytest_sessionstart` を足した（振り返りの対処、教訓「使い捨ての出力は積み上がる」の昇格）。
