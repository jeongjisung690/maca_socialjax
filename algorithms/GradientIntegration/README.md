# MAPPO / MAE と勾配調整の統合実験

`clean_up` と `harvest_common_open` に対応する独立した実験実装です。既存の `algorithms/MAPPO/`、`MACA/`、
`FCGrad/` のファイルは変更せず、このフォルダに保存したコピーから実装しています。
環境・共通ラッパーなどの `socialjax` パッケージは既存のものを利用します。

GitHubには `runs/` と `diagnostics/` を含めません。学習結果・checkpoint・診断資料への
以下のリンクはローカルで生成したファイルを参照します。
`diagnostics/` に依存するテストは、そのフォルダがない環境ではスキップします。

## シナリオごとの配置

```text
GradientIntegration/
├── train.py / evaluate.py             # 共通の学習・評価CLI
├── trainers/mappo.py / mae.py         # 共通の推定器・学習ループ
├── gradient/ / integration.py         # 共通の勾配調整
├── config/
│   ├── clean_up/                      # 6条件の独立config
│   └── harvest_common_open/           # 6条件の独立config
└── runs/
    ├── clean_up/<手法>_seed<seed>/
    └── harvest_common_open/<手法>_seed<seed>/
```

`--config-name <シナリオ名>/<集団側>_<調整方式>` で選択します。
設定値を変更するときは各シナリオのディレクトリ内のYAMLを編集します。
`OUTPUT_DIR` を独自に指定する場合もシナリオ名を含めてください。
W&Bのrun名とtagにも `ENV_NAME` を含め、projectはClean Upが
`socialjax_clean_up`、Harvestが `socialjax_harvest` です。
Harvestでは `AppleCount_info` を環境の値のまま記録し、清掃指標は出力しません。

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mae_adaptive
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mappo_fcgrad
python -m algorithms.GradientIntegration.evaluate \
  algorithms/GradientIntegration/runs/harvest_common_open/mae_adaptive_seed30
```

旧 `train_cleanup`／`evaluate_cleanup` と旧trainer名は互換用の入口です。
旧 `--config-name mae_adaptive` などは `clean_up/mae_adaptive` へ解決します。
直下の `config/*.yaml` はHydra用の互換aliasなので、PythonでYAMLを直接読む場合は
`config/clean_up/*.yaml` などの実体を指定してください。
過去の `runs/` 直下の実験、`diagnostics/`、`reference/`、source manifestは
記録として元の場所に残します。過去の監査ツールも引き続きClean Up専用です。
新規の学習結果はシナリオ別のディレクトリへ保存します。

## 実験条件

| 集団側の推定器 | 勾配調整 | config |
| --- | --- | --- |
| MAPPO | FCGrad | `config/<シナリオ名>/mappo_fcgrad.yaml` |
| MAPPO | C+V・負の保護水準あり | `config/<シナリオ名>/mappo_adaptive.yaml` |
| MAE | FCGrad | `config/<シナリオ名>/mae_fcgrad.yaml` |
| MAE | C+V・負の保護水準あり（統合提案手法） | `config/<シナリオ名>/mae_adaptive.yaml` |
| MAPPO | 集団側のみ（修正版の対照条件） | `config/<シナリオ名>/mappo_collective.yaml` |
| MAE | 集団側のみ（修正版の対照条件） | `config/<シナリオ名>/mae_collective.yaml` |

Clean Up のconfig初期値は `observation_version: corrected` です。
`ENV_KWARGS.observation_version=legacy` を指定すると、MAPPO・MAEの全勾配調整方式で
legacy観測を使って学習・評価できます。Harvestにはこの引数を渡しません。
両シナリオとも共有Actorです。MAE は
`MACA.MODE: maca_full`、`MACA.ADVANTAGE_SOURCE: full_maca_gae`、
`MACA.PSI_TYPE: varmin` を使います。各configは独立しており、既存実験のconfigを
Hydraで継承しません。Hydra自身のファイル出力は無効化しています。

実行は **`SocialJax/` を作業ディレクトリ**とし、既存のSocialJax用Python環境で行います。

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m algorithms.GradientIntegration.train --config-name clean_up/mappo_fcgrad
python -m algorithms.GradientIntegration.train --config-name clean_up/mappo_adaptive
python -m algorithms.GradientIntegration.train --config-name clean_up/mae_fcgrad
python -m algorithms.GradientIntegration.train --config-name clean_up/mae_adaptive
```

`SEED=31` などを追加するとseedごとに保存先が分かれます。`NUM_SEEDS=1` を前提とします。
既存の保存先は上書きせず停止します。同一手法・seedで設定を変える場合は
`OUTPUT_DIR=./algorithms/GradientIntegration/runs/<シナリオ名>/<別名>` を指定してください。

legacy観測で比較する例です。観測版ごとに保存先を分けます。

```bash
python -m algorithms.GradientIntegration.train --config-name clean_up/mae_adaptive_revision \
  ENV_KWARGS.observation_version=legacy \
  OUTPUT_DIR=./algorithms/GradientIntegration/runs/clean_up/mae_adaptive_revision_legacy_seed30
```

保存される `config.yaml` とW&Bのconfig・タグにも観測版が記録されます。
後から `algorithms.GradientIntegration.evaluate` で評価するときも、保存された観測版を使います。

初期設定の学習予算は各条件160,000,000環境ステップです。
W&Bの既定値は元のconfigと同じ `online` で、`WANDB_MODE=disabled` なら通信しません。

## Clean Upの立ち上がりによる自動再試行

`retry_train` は、**同じseed**で新しいプロセスを起動し直します。
各試行は、**2,000,000環境ステップまで（期限ちょうどを含む）に
`returned_episode_returns >= 40` を一度でも記録すれば合格**です。
判定値は既存のrollout単位のログ集計値を使います。
エージェント単位の最大値や独立した評価エピソードのreturnではありません。

```bash
python -m algorithms.GradientIntegration.retry_train \
  --config-name clean_up/mae_adaptive_revision SEED=30
```

`mappo_*`・`mae_*` の各configで利用でき、観測版などの既存overrideも同じように渡せます。
`TOTAL_TIMESTEPS` は160Mなど本来の総予算のままにしてください。
合格後はActor・Critic・Adam・環境・乱数状態・MAEのψ状態を引き継いで継続します。
最初から全予算に対する学習率を使い、判定期限を学習率減衰の終点にしません。
合格が確定した後に報酬が下がっても、立ち上がり判定で停止することはありません。

初期値は最大10試行です。`+RETRY_MAX_ATTEMPTS=20` で上限を変更でき、
`+RETRY_MAX_ATTEMPTS=0` は合格まで回数制限なしで再試行します。
試行上限に達すると終了コード75で終了します。通常の `train` は再試行しません。
seedを固定するため、完全に決定的な実行環境では結果も同じになります。

既存の `OUTPUT_DIR` を削除せず、その隣に
`<OUTPUT_DIR名>_retries_<固有ID>/` を新しく作ります。
各試行はその中の `attempt_001/`、`attempt_002/` のような個別フォルダです。
不合格試行については、このランチャーが作成し、不合格を確認したフォルダと
対応する起動用JSON・標準出力ログだけを削除します。
`+RETRY_KEEP_FAILED=true` を指定すると、不合格のファイルも残せます。
既に存在していたrunや、実行エラー・中断の試行は自動削除しません。
コンパイル失敗や実行エラーは学習不成立と区別し、再試行せず停止します。

削除前に `summary.json` に試行番号・seed・期限までの最大リターン・初回到達step・
消費step・処理時間を保存します。合格して最後まで学習した試行のフォルダは保持します。
一覧の `total_env_steps` と `rejected_env_steps` は判定・学習が完了した試行の集計です。
エラーや中断の途中消費量はこの合計に含めず、保存したログを確認してください。
W&B上の履歴は削除せず、`startup_retry/status` に判定結果を残します。

判定は学習ループ内で行い、実行中のGPUプロセスをログ監視で強制終了する方式は使いません。
判定期間中は通常の `LOG_INTERVAL_UPDATES` によらず毎rolloutの値を保存します。
完了時の `startup_status.json` と `final_training_metrics.json` に判定が入り、
再試行モードでは返却するメモリ上のmetricsは最後のrolloutだけになります。
通常のJSONL履歴とW&B履歴は引き続き保存します。
判定期限はrollout境界に一致する必要があります（既定の8環境×50 stepsでは2Mが一致）。

## 改訂版の適応型勾配調整（adaptive_revision）

`adaptive_gradient_adjustment_revision.md` の方式は、旧 `adaptive` と独立した
`gradient/adaptive_revision.py` に実装しています。旧方式の計算モジュール・既存YAML・
`reference/` は変更していません。`GRADIENT_METHOD: adaptive_revision` のときだけ
新しい保護水準と混合則を使い、旧 `adaptive` は従来の計算経路を使います。

Harvest／Clean Upの両方に `mappo_adaptive_revision.yaml` と
`mae_adaptive_revision.yaml` を追加しました。既存の学習CLI・評価CLIを利用でき、
保存先とW&Bのrun名・tagには `adaptive_revision` が入ります。

```bash
# SocialJax/ で実行
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mae_adaptive_revision
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mappo_adaptive_revision

# 正側の幅だけを変更する例（seedや出力先も必要に応じて変更）
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mae_adaptive_revision \
  ADAPTIVE_REVISION_H_POSITIVE=51.0
```

| 設定 | Harvest初期値 | Clean Up初期値 | 意味 |
| --- | ---: | ---: | --- |
| `ADAPTIVE_REVISION_H_POSITIVE` | 20.4 | 37.4 | 正の半飽和点。`rho(H+)=0.5` |
| `ADAPTIVE_REVISION_H_NEGATIVE` | -10.2 | -18.7 | 負の半飽和点。`rho(H-)=-0.5` |

初期値は、具体値が指定されていない正側を暫定的に `H+=2H`、負側を `H-=-H` としたものです。
性能に基づいて選んだ値ではありません。両幅は独立に調整できます。
旧ρの正側上限も変わるので、`H+>H` だけでは旧設定より保護が弱くなるとは限りません。
例えばHarvestの旧 `rho_max=0.2` に対し、原点付近のρの傾きを同じにする幅は
`H+=H/0.2=51.0` です。初期値20.4では、この傾きは旧設定の2.5倍になります。
`FCGRAD_RHO_MAX` と旧 `FCGRAD_RHO_H` は改訂版にはなく、旧方式の保護・混合則の設定を
混ぜると検証時に停止します。保護水準の上下限は固定の ±1 です。

行動前の `C+V` からサンプルごとにρを計算し、PPO中は固定します。勾配推定・正規化・
グループ内のρの平均・サンプル数による共有Actorへの集約は旧方式と同じです。
グループは各IDの `h>0` と `h<=0` です。各勾配ペアについて衝突時だけ個人勾配を
集団勾配に直交化し、提案の個人保護下限τを満たす最大のβを選びます。
非衝突で `h<=0` のグループは集団勾配を使い、非衝突で正のρの場合も
集団勾配だけで制約を満たせばβ=1です。

`gradient_beta_mean`、`gradient_rho_mean`、局所・共有後の制約違反率と最小余裕を記録します。
改訂版の `gradient_collective_only_fraction` はβ=1となった有効グループのサンプル割合です。
旧方式ではこの指標は `FCGRAD_NEGATIVE_H_COLLECTIVE` による明示的な迂回の割合です。
保護制約はグループごとの調整直後に対するもので、共有Actorへの集約、`FCGRAD_MIX` による
再混合、entropy、勾配clip、Adam後の更新や実報酬の保証ではありません。
実験設定の `FCGRAD_MIX=1.0` で提案の調整結果をそのまま集約します。

検証は以下で実行できます。数式の独立計算、衝突時の旧方式との一致、ゼロ・微小勾配、
設定の隔離、Actorへの接続、遅延開始・mix=0、両シナリオ・両推定器のPPO更新を含みます。

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
XLA_FLAGS=--xla_cpu_parallel_codegen_split_count=1 \
python -m unittest algorithms.GradientIntegration.tests.test_adaptive_revision -v
```

## 学習処理と安定性修正

`trainers/mappo.py` と `trainers/mae.py` は元のMAPPOとMACAの
Clean Up学習ループから作成しています。Actorと集団Criticのネットワーク定義は
変更していません。MAPPOのCNN後段の隠れ層は16、MAEは既存のAttention・Q推定器です。
2026-11-30の修正で、以下の学習条件を変更しました。元の単体MAPPO／MAEや
`reference/` を編集せず、このフォルダ内の実装・configに適用しています。

- MAPPOのミニバッチ更新は2026-12-05に単体MAPPOと同じ仕様へ変更しました。
  各ミニバッチはepoch開始時のパラメータ・Adam状態・カウントから更新し、
  最後のミニバッチの結果だけを次のepochへ引き継ぎます。
  全 `mappo_*` 条件のActor・集団Critic・個人Criticに適用され、
  4ミニバッチ×2 epochなら、1 rolloutあたり実質2更新です。
  MAEは引き続き全ミニバッチの更新を順に引き継ぎます。
- 集団側のGAEには、その行動の結果として返された実際の遷移のdoneを使います。
  MAEの `full_maca_gae`、varmin候補のGAE、Critic用targetもこの処理を使用します。
- 集団側の学習報酬は `mean(info.original_rewards)` です。全IDに同じ平均報酬を渡し、
  環境が返す共有報酬の合計／平均設定に依存しません。
- `(時刻, 環境)` の組をシャッフルし、各組の全IDを同じミニバッチへ入れます。
  `NUM_ENVS * NUM_STEPS` が `NUM_MINIBATCHES` で割り切れる必要があります。

集団価値は旧版と同様、平均個人報酬の将来returnを独立した集団Criticで推定します。
個人Criticの出力を平均して集団Criticを置き換える構成ではなく、推定値の数値上の
完全一致を強制しません。MAEは平均報酬の尺度で既存のbaseline／GAE推定方式を使います。
学習中のreturn・公平性と最終評価は従来どおりの尺度を保ちます。
`collective_reward_mean` は、実際に集団側へ渡した学習報酬の平均を記録します。

学習率はconfigからそれぞれ独立に指定できます。

```yaml
LR: 0.001                           # Actor
CRITIC_LR: 0.0005                    # 集団Critic（旧版と同じ初期値）
INDIVIDUAL_CRITIC_LR: 0.0005          # 個人Critic
```

HydraのCLIでも `CRITIC_LR=0.0005` などを指定できます。
`ANNEAL_LR=true` の減衰式は従来どおり、1 rolloutあたり
`NUM_MINIBATCHES * UPDATE_EPOCHS` 回のOptimizer更新を想定しています。
MAPPOは実際には `UPDATE_EPOCHS` 回だけカウントが進むため、単体MAPPOと同様、
減衰の進み方は想定の `1 / NUM_MINIBATCHES` になります。
MAEは全予算の終わりまで線形減衰します。rollout長の切り替え時にも
学習率やAdamの状態をリセットしません。
`actor_learning_rate` と `critic_learning_rate` はそのrolloutの更新開始時の値です。
個人Criticの更新の引き継ぎ方も、上記のMAPPO／MAEそれぞれの仕様に従います。

MAEのconfigのwarmupは現在すべて0です。MAEで正の値を指定すると、その間はActorの
パラメータ・Adam状態・学習率カウントを凍結し、Actorの減衰期間からwarmup分を除きます。
個人Criticは最初のrolloutから学習します。MAPPOにはwarmupを追加していません。

個人Criticは既存FCGradの `IndividualCritic` と同じ独立したCNN＋個人価値headです。
個人側は共有前の `info.original_rewards` と、その個人CriticによるGAE・PPO目的を使います。
損失は既存FCGradと同じ
`0.5 * VF_COEF * INDIVIDUAL_CRITIC_LOSS_WEIGHT * clipped_MSE` です。
個人側GAEも実際の遷移の終端を使用します。初期化キーは集団Criticのキーから
`fold_in` で導出し、Actor・集団Critic・環境の初期化用の乱数splitは維持します。

集団側のアドバンテージはミニバッチ全体で標準化します。個人側はID別に
標準化した後に群分けします。各IDのサンプル数は等しく、adaptiveの不足／余裕群の
件数は異なり得ます。条件付き平均勾配をサンプル数に比例して集約するため、
調整前の集団側はそのミニバッチ全体のPPO目的に対応します。空の群は重み0です。

`GRADIENT_METHOD=collective` または **`FCGRAD_MIX=0`** では、調整を加える前の
PPO損失の勾配をそのままActorのOptimizerに渡します。対照条件にも同じ平均報酬・
全IDを揃えたバッチ・終端修正・学習率を適用します。修正前の単体MAPPO／MAEとは
学習条件が異なるため、そのパラメータや学習曲線との一致を検証条件にはしません。
調整を使う条件では、方策サロゲートの上昇勾配を調整してからエントロピー勾配を一度加え、
勾配クリップとAdamに渡します。

GPUのClean Up環境には重複scatter書き込みによる非決定性が別途あります。
[過去のMAPPO一致検証](diagnostics/mappo_equivalence_20261130.md)と
`audit_mappo_equivalence.py` は修正前の互換性を調べた記録・比較ツールです。
今回の変更でGPUの完全再現性や長期性能の改善まで保証するものではありません。

## 勾配調整の開始を遅らせる

Harvestの改訂版には、最初の **5,000,000環境ステップを集団勾配のみ**で学習する
独立したconfigもあります。`SocialJax/` から次のように実行します。

```bash
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mae_adaptive_revision_delay5m
python -m algorithms.GradientIntegration.train --config-name harvest_common_open/mappo_adaptive_revision_delay5m
```

両configとも `GRADIENT_START_ENV_STEPS: 5000000` です。既定の5環境×100ステップでは、
最初の10,000 rolloutの更新は調整なし、開始時点が5,000,000ステップとなる
10,001番目のrolloutのPPO更新から `adaptive_revision` を使います。
ステップ数は全環境の遷移数の合計で、エージェント数を掛けません。
報酬値による判定は行わず、指定したステップ数で切り替えます。

追加時点の各 `*_adaptive_revision.yaml` から保護パラメータなどを引き継いだ独立YAMLです。
保存先は `runs/harvest_common_open/<推定器>_adaptive_revision_delay5m_seed<seed>/`、
W&Bには `GRADIENT_DELAY_5M` tagを付けます。既存の即時開始configとは別に編集できます。
総学習予算160Mには最初の5Mも含まれます。開始位置だけを変更するときは
`GRADIENT_START_ENV_STEPS` を上書きし、別実験には別の `OUTPUT_DIR` を指定します。

MAPPO FCGrad／adaptiveとMAE FCGradのconfigは、最初の300万環境ステップを
集団側のPPO勾配で学習し、その後調整を有効にします。MAE adaptiveのconfigは
`GRADIENT_START_ENV_STEPS: 0` で、最初から調整します。両シナリオで同じ初期設定です。

```yaml
GRADIENT_START_ENV_STEPS: 3000000
```

調整前はエントロピー項を含む元のActor勾配をそのまま使い、集団・個人Criticは
最初から更新します。切り替え時にパラメータ・Adam・学習率・MAEのvarmin・
累積個人報酬・環境状態をリセットしません。既存の `CRITIC_WARMUP_UPDATES` が
正なら、その期間のActor凍結は引き続き適用されます。Actorも最初から学習する
比較には `CRITIC_WARMUP_UPDATES=0` を指定します。

環境ステップ数は全環境の遷移数の合計で、ID数は掛けません。
消費済みステップが指定値以上になった後に開始する最初のrolloutから調整します。
指定値がrollout境界と一致しなければ、次の境界まで調整なしで進めます。
400遷移／rolloutの場合、300万で終わるrolloutまでは調整なし、
300万から300万400までを収集するrolloutのPPO更新から有効です。
この開始位置は `NUM_STEPS_SWITCH_ENV_STEPS` とは独立しています。

`gradient_adjustment_enabled` が0なら調整なし、1なら調整ありです。
MAEのActor凍結中も0になります。`rollout_start_env_step` がその更新の
判定に使った値で、`env_step` は収集終了時点です。ログ間隔によらず、
調整開始境界の前後のrolloutも記録します。

従来どおり最初から調整する場合は、CLIまたはconfigで
`GRADIENT_START_ENV_STEPS=0` に戻します。キーを省略したconfigも0として扱います。
collective対照条件と `FCGRAD_MIX=0` はこの設定によらず調整しません。

```bash
python -m algorithms.GradientIntegration.train --config-name clean_up/mae_adaptive \
  GRADIENT_START_ENV_STEPS=3000000 \
  OUTPUT_DIR=./algorithms/GradientIntegration/runs/clean_up/mae_adaptive_delay3m_seed30
```

これは新規に起動する実験用の設定です。既に実行中のrunは変更されません。
効果を比較する際は、開始位置以外の設定とseedを揃えます。

## 初期期間の環境数とrollout長を変更する

次の設定で、初期期間だけ環境数とrollout長を変更できます。
現在の `mae_adaptive.yaml` は `NUM_STEPS_SWITCH_ENV_STEPS: 0` で切り替えを
無効にしており、その設定は今回の勾配調整開始の追加でも維持しています。

```yaml
NUM_ENVS: 8                        # 切り替え後の並列環境数
INITIAL_NUM_ENVS: 4                # 初期期間の並列環境数
NUM_STEPS: 50                       # 切り替え後のrollout長
INITIAL_NUM_STEPS: 100              # 初期期間のrollout長
NUM_STEPS_SWITCH_ENV_STEPS: 1500000  # 全環境の合計遷移数。0なら切り替えなし
```

4環境×100ステップを3,750 rollout実行して150万環境ステップに到達した後、
8環境×50ステップへ切り替えます。既存4環境の状態・観測・done・途中の個人returnは継続し、
追加4環境だけを独立した乱数でresetします。新規環境のdoneと累積returnは0です。
doneの保存順序はID優先なので、環境を追加するときも各IDの既存環境の対応を維持します。
追加resetは現在の学習乱数からfold_inで分離し、学習用の乱数状態を巻き戻したり消費したりしません。
Actor・両CriticのパラメータとAdam、MAEのvarmin状態、FCGradの固定初期状態集合も引き継ぎます。
rollout境界のbootstrapは従来どおり行い、切り替え自体をエピソード終端にはしません。

UPDATE_EPOCHSとNUM_MINIBATCHESは両期間で同じです。1回の収集量は両期間とも400遷移なので、
7体・4ミニバッチなら1ミニバッチは両期間とも700サンプルです。
環境ステップあたりのOptimizer更新回数も維持します。
`TOTAL_TIMESTEPS=160000000` なら全400,000 rolloutで、収集量は正確に160Mです。
MAEの学習率は消費した環境ステップに合わせて減衰し、Actorはwarmup分を減衰期間から除きます。
MAPPOの減衰カウントは上記の単体MAPPOと同じ更新仕様に従います。
個人Criticの減衰式も従来どおりですが、MAPPOは各epochの最後の更新だけが残ります。

warmupは従来どおりrollout数による指定です。この設定でMAEのwarmupが1000なら
40万環境ステップを消費し、従来の8×50と同じです。warmup設定値・Critic学習率は変更していません。

ログの `env_step` とcheckpoint名は両期間の実収集量を累積した値です。
`rollout_num_envs` と `rollout_num_steps` で4×100→8×50の切り替えを確認できます。
LOG_INTERVAL_UPDATESはrollout数なので、既定の10更新ごとのログは両期間とも4,000環境ステップ間隔です。
ログ間隔によらず、切り替え直前のrolloutと切り替え後の最初のrolloutは必ず記録します。
追加環境のLogWrapperが持つ直近完了returnは、最初のエピソードが終わるまで0です。
従来定義の `returned_episode_returns` にはこの0も含まれるため、切り替え直後の一時的な低下を
方策性能の低下だけと解釈しないでください。完了エピソードの `personal_team_return` と
`personal_episode_count` も併せて確認できます。指標の定義は変更していません。
切り替え位置は `INITIAL_NUM_ENVS * INITIAL_NUM_STEPS` の倍数、残り予算は
`NUM_ENVS * NUM_STEPS` の倍数で指定し、両期間で全IDを揃えて分割できる必要があります。
不整合な指定は実行前にエラーにし、暗黙の丸めや予算の切り捨てはしません。
環境数を減らして進行中の環境を捨てる指定は未対応です。

前の「環境数8固定・100→50」条件は `INITIAL_NUM_ENVS=8` で選択できます。
INITIAL_NUM_ENVSを省略した古いconfigも、NUM_ENVSと同じ環境数で動きます。

固定50ステップの既存条件を再現する場合は、次のように無効化します。

```bash
python -m algorithms.GradientIntegration.train --config-name clean_up/mae_collective \
  NUM_STEPS_SWITCH_ENV_STEPS=0 \
  OUTPUT_DIR=./algorithms/GradientIntegration/runs/clean_up/mae_collective_fixed50_seed30
```

この設定は新しく起動する学習に適用されます。既に実行中のrunの設定は変わりません。

## 調整方式

FCGradは、rollout開始時の個人Criticで固定初期状態集合を評価し、ID間の平均価値から
衝突時の優先側を決めます。元configと同じく `BETA: 0.7`、衝突時は完全射影です。

適応型は `reference/FCGrad/config/fcgrad_cnn_cleanup_separate_total_reward_signed_adaptive.yaml`
の方式です。行動前の累積個人報酬Cと収集時の個人Vから
`h = mean(C+V) - (C+V)` を同一時刻・環境のID間で計算し、各IDのサンプルを
`h > 0` と `h <= 0` に分けます。Cはrolloutをまたいで保持し、実エピソード終端でリセットします。
hとrhoは収集時に固定し、PPO epoch間で再計算しません。

正側の上限0.5、負側の極限-1、`H=18.7`、
`f(h)=tanh(log(3)*h/(2H))` を使用します。サンプルごとにrhoへ変換してから群内平均を取り、
既存の符号付き下限制約のLPで混合率betaを求めます。集団目的の傾きが同値の場合は
個人側端点を選択し、調整済み勾配を全ID・群のサンプル数に比例して集約します。
このモードでは `BETA` はLPの混合率を決めません。

`gradient_local_violation_fraction` は群内で調整した直後、
`gradient_shared_violation_fraction` は共有Actorへ集約した直後の個人下限制約の違反率です。
いずれもエントロピー・勾配クリップ・Adamを適用する前の診断です。
`gradient_min_*` はそのrollout内の全更新における最小マージンです。
違反判定は既存FCGradの相対許容誤差を引き継いでいます。境界付近ではFP32の丸めで
ごく小さな負のマージンが記録されるため、違反率と最小マージンを合わせて確認してください。
個々の群での制約が成立しても、共有集約後・Adam適用後や最終リターンの制約を保証しません。

## h < 0 で集団勾配をそのまま使う比較条件

`FCGRAD_NEGATIVE_H_COLLECTIVE: true` で、総報酬スコア差が厳密に負の
サンプル群には、衝突・非衝突によらず集団側の勾配をそのまま使います。
`h > 0` は従来の適応型保護、`h = 0` は従来のrho=0の制約を維持します。
この条件だけ群を `(h>0, h<0, h=0)` に分け、各ID・群の勾配を従来どおり
サンプル数で重み付けして共有Actorへ集約します。エントロピー・クリップ・Adamは
その後に適用します。rhoの記録値は従来の写像のままで、負値群の更新には使いません。

キーの省略時・false指定時は従来の符号付き適応型です。
Harvest用に、既存の学習設定をコピーした次の独立configを追加しています。
元のconfigとの差は、このフラグと保存先・W&Bタグのみです。

```bash
# SocialJax/ を作業ディレクトリにする。学習量は既存と同じ160M。
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m algorithms.GradientIntegration.train \
  --config-name harvest_common_open/mae_adaptive_negative_h_collective
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m algorithms.GradientIntegration.train \
  --config-name harvest_common_open/mappo_adaptive_negative_h_collective
```

保存先は `runs/harvest_common_open/mae_adaptive_negative_h_collective_seed30/`
などです。seedはCLIの `SEED=31` などで変更できます。
元configと同じくW&Bは既定でonlineです。通信しない場合は
`WANDB_MODE=disabled` を追加します。
既存のClean Up用adaptive configでも、CLIに
`+FCGRAD_NEGATIVE_H_COLLECTIVE=true` と一意な `OUTPUT_DIR` を追加して選択できます。

`gradient_collective_only_fraction` は、その更新のサンプル数に占める
集団勾配への直接切り替え対象の割合です。負値群のbetaは厳密に1になります。
制約診断では、この群の下限欄に純粋な集団勾配による個人方向微分を記録します。
この参照値と共有集約後の値との差は、解除した個人保護制約の違反を意味しません。

## 保存・評価

### 固定ActorによるClean Upの負担・衝突診断

`diagnostics/analyze_frozen_cleanup_conflicts.py` は学習ループとは独立した診断です。
`checkpoints/clean_up_step100000000.pkl` をlegacy観測・7体・relu・4並列環境で固定し、
100ステップごとにID別の清掃アクション・個人報酬とMonte Carloサロゲートの勾配を測ります。
元のActorは更新せず、元MAEのCritic・固定psiによる推定器も復元しません。
全エピソードから終端までの割引returnを求めてから区間を切り、区間末尾で打ち切りません。

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -m algorithms.GradientIntegration.diagnostics.analyze_frozen_cleanup_conflicts \
  --checkpoint checkpoints/clean_up_step100000000.pkl \
  --output algorithms/GradientIntegration/diagnostics/my_frozen_cleanup_analysis \
  --num-envs 4 --window 100 --baseline-episodes 32 --episodes 32 --state-baseline
python -m algorithms.GradientIntegration.diagnostics.summarize_frozen_cleanup_conflicts \
  algorithms/GradientIntegration/diagnostics/my_frozen_cleanup_analysis
```

`--state-baseline` は独立32エピソードで診断用価値MLPだけを学習し、別の16エピソードで
epochを選び、さらに独立した32エピソードで分析します。入力は固定ActorのCNN表現、
全IDの行動前までの累積報酬・清掃回数、時刻です。現在の行動やその結果は含みません。
フラグ省略時は独立エピソードの時刻・ID別平均returnを基準値にします。
どちらも同じ分析軌跡で基準値0の感度分析を行います。

2026-12-02の初回調査は
`diagnostics/frozen_cleanup_legacy_100m_20261202_state_value/` に保存しました。
32分析エピソードで、清掃回数と最終報酬不足のID間Spearman相関の平均は0.943、
清掃回数と衝突頻度はID内ペアで0.524、全IDの行動を含む診断で0.596でした。
95%区間はエピソードを単位とするbootstrapで、学習seed間の不確実性は含みません。
診断用価値MLPの独立検証での相対価値の説明分散は0.701です。
ただし基準値への感度と分割標本の平均勾配方向の不一致が残り、固定化の検出能力や
勾配調整の効果を証明した結果ではありません。清掃は実際の除去量でなくアクション回数です。
最初の `frozen_cleanup_legacy_100m_20261202/` はGPU数値精度の検査で問題があり、
`status.json` のとおり解釈対象から除外しています。

### 清掃担当の交代と衝突IDの追従

`diagnostics/analyze_saved_cleanup_critics.py` は `state` と `config` を含む
FCGradの完全checkpointを読み、Actor・個人Critic・集団Criticをすべて固定して診断します。
`checkpoints/final_copy.pkl` はこの形式で、同じActorを抽出したものが
`checkpoints/final_actor.pkl` です。保存条件はcorrected・8環境・50ステップrolloutです。

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -m algorithms.GradientIntegration.diagnostics.analyze_saved_cleanup_critics \
  --checkpoint checkpoints/final_copy.pkl \
  --output algorithms/GradientIntegration/diagnostics/my_saved_critic_exchange_analysis \
  --episodes 64 --window 100
```

元の50ステップrollout境界でbootstrapしたGAEを用います。主解析は保存設定と同じ
ID別・ミニバッチ別の標準化規則ですが、ミニバッチの並べ替えは新しい診断用乱数です。
非標準化GAE、保存価値をbaselineとするMonte Carlo推定も同じ軌跡で比較します。
過去のOptimizer更新や調整後のActor変位は再現しません。

交代イベントは勾配を見ずに、前後各2区間（各200ステップ）で判定します。
清掃回数が全ID平均より多い状態から少ない状態へ移るIDと、その逆のIDがあり、
実際の清掃回数も前者で減り後者で増えた場合を対象とします。同時に複数組があれば
清掃回数の移動が最大の組を選び、区間長1・3でも感度分析します。
旧担当の衝突が減り、新担当の衝突が増えるかを相対差の前後変化で測ります。
bootstrapはイベントでなくエピソードを単位にし、同じエピソード内の依存を保ちます。

2026-12-02の `final_copy.pkl` 診断は
`diagnostics/cleanup_role_exchange_20261202/final_copy_checkpoint_values/` に保存しました。
64エピソード中38エピソードで200ステップ持続する相互交代を71件検出しました。
主解析のID内ペアでは旧担当の衝突頻度が40.8%→11.3%、新担当は21.1%→38.7%、
全IDの行動を含む個人勾配と集団勾配の診断では37.3%→15.5%、13.4%→33.1%でした。
ただし前後で衝突頻度の大小関係まで逆転したのはそれぞれ13/71、12/71件です。
個人の自分の行動由来の勾配と共有集団方向の診断では明確な追従を確認できません。
役割の交代と衝突の平均的変化は対応しますが、単一の衝突IDで交代を確実に検出した
結果ではありません。100・300ステップ持続条件と非標準化GAE・MCの感度分析も保存しています。

既定の保存先は `runs/<シナリオ名>/<集団側>_<調整方式>_seed<seed>/` です。

- `config.yaml`：解決済みの実験設定。
- `source_manifest.json`：元ソースとコピーのハッシュ記録。
- `implementation_hashes.json`：実行した新実装のPythonファイルのハッシュ。
- `training.jsonl`：指定rolloutの学習・調整診断。既定で10更新ごと、および最初と最後。
- `checkpoints/`：`CHECKPOINT_INTERVAL_STEPS` ごとの評価用Actorパラメータ（現在の既定値は150,000,000）。
- `actor.pkl`：最終Actorパラメータ。既存のMAPPO／MAEと同じparams形式。
- `training_state.pkl`：最終のActor・両Critic・Optimizer・環境・乱数・MAE状態。
- `final_training_metrics.json`：最後のrolloutの学習診断。
- `evaluation.json`：固定評価seedによる最終エピソード評価。

`training_state.pkl` の保存は調査・状態保持用で、再開用CLIは今回実装していません。
長時間学習途中の完全状態保存も対象外です。周期checkpointは評価用Actorのみです。
`training.jsonl` の各記録はそのrolloutの値であり、ログ間隔全体の合計ではありません。

W&Bで比較する主要な学習ログは全手法で次の4つです。横軸は `env_step` を使用します。

| 指標 | W&Bログ名 | 算出方法 |
| --- | --- | --- |
| 単体手法と比較するreturn | `returned_episode_returns` | 元のLogWrapperが保持する直近終了エピソードのreturnを、rolloutの全時刻・環境・agentで平均。元実装から変更しません。 |
| 最小個人return | `train/min_return` | 既存FCGradと同じ、終了エピソードごとの最小個人returnの平均。 |
| Jain指数 | `train/jain_positive_episodes` | 既存FCGradと同じ、非ゼロの終了エピソードごとのJain指数の平均。 |
| Gini係数 | `train/gini_positive_episodes` | 既存FCGradと同じ、非ゼロの終了エピソードごとのGini係数の平均。 |

W&Bの `train/min_return` は、JSONL・内部の `personal_min_return` に対応します。
W&Bへの `personal_min_return` という名前での出力は行いません。
算出方法は既存FCGradの `train/min_return` と同じく、rollout内で終了した
各エピソードの最小個人リターンを平均します。`personal_episode_count=0` の場合は
内部ではNaN、JSONではnullとし、W&Bにはその指標を送らず、実際の最小個人リターン0と区別します。
この場合の `personal_team_return` など、他の集計の0は引き続き未観測を表します。
`personal_team_return` は補助ログで、主要なreturnの比較には上表の
`returned_episode_returns` を使います。
学習中はW&Bへ **`train/jain_positive_episodes`** と **`train/gini_positive_episodes`** を
記録します。既存FCGradの `fairness` と `masked_mean` と同じ計算・集計です。
共有前の割引なし個人リターンから各終了エピソードのJain/Giniを計算し、チーム合計
リターンが正の終了エピソードだけで平均します。全員報酬0の終了エピソードと未終了の
サンプルは含めず、対象0件なら内部ではNaN、JSONではnull、W&Bにはその指標を送りません。
これは既存FCGradの `append_record` → `log_record` と同じ欠損値の扱いです。
既定のClean Up（1000ステップ）では、切り替え後の50ステップのrolloutを20回収集するごとに
エピソードが終了します。10更新おきのログのうち、およそ半分は終了エピソードがなく、
これらの指標に点がありません。Jain/Giniは全員報酬0の終了エピソードも除外します。
補助指標の `personal_team_return` などの0は上記のとおり維持します。
JSONLでは `jain_positive_episodes`、`gini_positive_episodes` のキーで保存します。
`personal_jain_given_nonzero` と `personal_gini_given_nonzero` も同じ値の別名として残します。
`personal_nonzero_episode_count` はこの集計の対象エピソード数です。

最終評価は既定で32エピソード、共通の `TEST_SEED: 900030` を既定とします。
共有前の個人報酬によるチーム合計、最小個人リターン、Jain指数、Gini係数、
報酬0の個体を含むエピソード割合を記録します。全員報酬0のエピソードではJain/Giniを
未定義（JSONのnull）とし、非ゼロエピソードだけの条件付き平均と件数を記録します。

```bash
python -m algorithms.GradientIntegration.evaluate \
  algorithms/GradientIntegration/runs/clean_up/mae_adaptive_seed30
```

## 検証

```bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/gradient-integration-mpl \
  python -m unittest discover -s algorithms/GradientIntegration/tests -t . -v
python -m algorithms.GradientIntegration.verify_isolation
```

今回のCPU検証では、一括実行中にJAXのコンパイルがネイティブ異常終了したため、
モジュール・テスト単位にも分割して確認しています。シナリオ対応だけを確認する例です。

```bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/gradient-integration-mpl \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_parallel_codegen_split_count=1 \
  python -m unittest algorithms.GradientIntegration.tests.test_scenarios -v
```

テストは実際のClean Up／Harvest・PPO更新ループを使用し、以下を確認します。

- 両シナリオの12設定と旧CLI aliasが解決でき、既定の保存先が混ざらないこと。
- Harvestの6条件で両Critic・Actorが更新され、評価が共有前の個人報酬を集計すること。
- ネットワーク定義がコピー元と同じこと。
- 修正版の集団側のみ／調整率0でパラメータ・Adam・環境・乱数・MAE状態が一致すること。
- 4手法のActor・集団Critic・個人Criticの更新回数と、MAEのwarmup中のActor凍結。
- rollout長の切り替え、境界でのMAE全状態の一致、実環境ステップ・学習率・checkpointの整合。
- 4×100→8×50の収集量・更新頻度の一致、既存環境の保持、新規環境だけのreset、ID優先doneの再配置。
- 平均報酬の尺度、実際の終端、reset後の価値の遮断、新エピソードの最初のGAE。
- 旧FCGradと同じ組の選択・ID順序・観測の取り出しと、終端までの学習率減衰。
- configの学習率が実際のOptimizerへ反映されること。
- 条件付き勾配、符号付き保護水準、累積報酬と公平性ログの終端処理。

`reference/` は未編集の資料です。`source_manifest.json` は初回作成時点の
既存ソース／設定416ファイルを記録しています。`verify_isolation` はその時点からの差を
報告します。今回の整理前から元MAPPO・MACAのCleanup config 2ファイルと、MAPPOの
territory_openの実装・configに差があります。回帰テストではこの既存差分4件を
除外し、残りの原本と全snapshotのハッシュを検証します。これら4ファイルは編集しません。
小規模なCPUテストはGPU上の長期性能分布を検証するものではありません。

小規模な動作確認の例です。本実験の性能評価には使いません。

```bash
JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/gradient-integration-mpl \
python -m algorithms.GradientIntegration.train --config-name clean_up/mae_adaptive \
  REQUIRE_GPU=false WANDB_MODE=disabled \
  NUM_ENVS=2 NUM_STEPS=2 NUM_STEPS_SWITCH_ENV_STEPS=0 \
  TOTAL_TIMESTEPS=12 NUM_MINIBATCHES=2 UPDATE_EPOCHS=2 \
  ENV_KWARGS.num_agents=2 ENV_KWARGS.num_inner_steps=3 \
  CRITIC_WARMUP_UPDATES=1 MACA.N_EMBD=4 MACA.ZS_DIM=8 TEST_EPISODES=2 \
  OUTPUT_DIR=./algorithms/GradientIntegration/runs/clean_up/my_smoke_mae_adaptive
```

`territory_open` は未対応です。HarvestのconfigはClean Upの学習設定を初期値として
複製しています。Harvestの `FCGRAD_RHO_H` は下記の独立した較正値へ変更しました。
この尺度の較正は学習性能を最大化するハイパーパラメータ探索ではなく、長期性能は未検証です。

## HarvestのH較正（2026-12-01）

`harvest_common_open` は **`FCGRAD_RHO_H: 10.18622`** を使います。
Clean Upの18.7からの暫定コピーを置き換え、MAPPO／MAE・全seedで共通に固定します。
FCGrad固定混合とcollective条件ではこのHを勾配調整には使用しません。

集団目的のみで学習したMAPPO／MAEのseed31・32、150M時点の4つのActorを固定しました。
既存checkpointはActorのみなので、各方策の個人Criticを別途、共有前の個人報酬の
割引Monte Carlo return（gamma=0.99）へ教師あり学習しています。Actorは更新しません。
個人Criticは本実装と同じ `IndividualCritic` を使用し、64エピソードで20 epoch学習、
独立した16エピソードのMSEが最小のepochを採用しました。較正用のエピソードでepochを選びません。

さらに別の評価seed811022で各32エピソード・1000ステップ・7体を収集し、
行動前の `h=mean(C+V)-(C+V)` のうち **h>0だけ** を全方策・時刻・IDからプールしました。
合計128エピソード、正のhが485,427件、中央値は10.186220169067383です。
設定値への丸め後もfloat32では同じ値です。方策別中央値の平均ではありません。

| 基準Actor | 正のhの中央値 |
| --- | ---: |
| MAPPO seed31 | 8.47893 |
| MAPPO seed32 | 8.68573 |
| MAE seed31 | 11.92479 |
| MAE seed32 | 12.56016 |
| 全サンプルをプール | **10.18622** |

エピソード単位のbootstrap 500回による95%区間は9.56676–10.78691です。
これは固定した4方策・学習済みCriticのもとでの評価エピソードのばらつきであり、
別の学習seedやCritic学習の不確実性を含みません。独立評価の個人相対価値の説明分散は
0.1959–0.3652で、4方策すべてでゼロ予測より誤差が小さくなりました。
個人CriticはActorと同時学習したものではなく、固定方策への事後学習である点を区別してください。

[較正記録・checkpoint/コードのSHA-256・Critic精度](diagnostics/harvest_common_open/rho_calibration_20261201.json)を保存しました。
生軌跡、学習済み個人Critic、epoch別の記録は
`runs/harvest_common_open/rho_calibration_20261201/` にあります。

同じ4つの基準Actorから再計測する場合は、新しい出力先を指定します。

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -m algorithms.GradientIntegration.calibrate_rho --require-gpu \
  --output algorithms/GradientIntegration/runs/harvest_common_open/rho_calibration_recheck
```

較正処理は元Actorのハッシュが終了時にも同じであることを検査し、既存の出力先は上書きしません。

## エピソード単位の衝突集中と報酬格差（2026-12-02）

固定Actorの既存評価データ（legacy 100M:32エピソード、final_copy:64エピソード）を
再集計しました。各1000ステップを100ステップの10窓に分け、各IDでcosine<0となる
窓の割合を衝突頻度とします。そのID間Giniと、共有前の最終個人報酬のID間Giniの
Spearman相関を、方策ごとに計算します。これは従来の「同じエピソード内で、清掃の多い
IDほど衝突が多いか」とは異なる問いです。新たな学習・軌跡収集は行っていません。

主分析local_pairの相関は、legacyが-0.109（エピソードbootstrap 95%区間
[-0.473, 0.276]）、finalが0.086（[-0.188, 0.342]）で、明確な関連を
確認できませんでした。報酬Gini中央値はそれぞれ0.396、0.055です。Jainによる
代替指標、衝突強度、衝突総量の順位による調整でも、主推定条件では関連を確認できません。
finalのMC推定による衝突強度だけは未補正区間が0を除きますが、主分析の正規化GAEと
非正規化GAEでは再現せず、頑健な関連とは扱いません。

各窓の衝突ID数を保ってIDを独立に再割り当てする参照分布も4096回計算しました。
観測Giniから参照平均Giniを引いた値の中央値はlegacyが+0.121、finalが-0.015です。
これは記述的な偏りの比較であり、IDの因果的な交換可能性を仮定した検定ではありません。
この差分と報酬格差の方策内相関も明確ではありません。観測設定と勾配推定方法が
方策間で異なるため、2方策をプールした相関や、方策差の因果的解釈は行いません。
各方策1 checkpoint、各エピソード10窓という制限と、finalの報酬格差の狭い範囲に
注意してください。全窓・全IDで勾配方向が定義できるエピソードのみを使用し、
ゼロ勾配を非衝突とは見なしません。衝突数0の集中度も未定義です。

[集計結果](diagnostics/episode_conflict_fairness_20261202/analysis_summary.json)、
[散布図](diagnostics/episode_conflict_fairness_20261202/episode_conflict_fairness.png)、
[エピソード別データ](diagnostics/episode_conflict_fairness_20261202/episodes.csv)を保存しています。
再計算は新しい出力先を指定します。

```bash
MPLCONFIGDIR=/tmp/gradient-integration-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m algorithms.GradientIntegration.diagnostics.analyze_episode_conflict_fairness \
  --legacy-run algorithms/GradientIntegration/diagnostics/frozen_cleanup_legacy_100m_20261202_state_value \
  --final-run algorithms/GradientIntegration/diagnostics/cleanup_role_exchange_20261202/final_copy_checkpoint_values \
  --output algorithms/GradientIntegration/diagnostics/episode_conflict_fairness_recheck
```

数式・欠損値・同順位・部分順位相関・ID参照分布は
`python -m unittest algorithms.GradientIntegration.tests.test_episode_conflict_fairness -v`
の4テストで検証しています。

## 角度全域と清掃担当IDの追加分析（2026-12-02）

同じ保存済みcosineから、各窓の角度を`degrees(arccos(clip(cosine,-1,1)))`で
計算しました。主分析local_pairにおける「エピソードごとのID別清掃合計とID別平均角度」
のSpearman相関の平均は、legacyが0.607（エピソードbootstrap 95%区間
[0.484, 0.717]）、finalが0.317（[0.227, 0.403]）です。同じデータの衝突頻度は
0.524、0.204でした。角度と頻度の相関の差をエピソード内で対応させた平均は、
legacyが+0.083（[0.024, 0.145]）、finalが+0.113（[0.041, 0.187]）です。
これらは各固定checkpointに条件づけた探索的な比較であり、学習seedを超える優位性は
検証していません。MC推定・full_individual_vs_shared_teamでは同じ優位性はありません。

同一IDについて窓間の清掃量と角度の順位相関を計算し、ID内平均・エピソードbootstrapを
取ると、legacyが0.112（[0.053, 0.168]）、finalが0.242（[0.214, 0.274]）です。
これは清掃量の時間変化との関連で、時間に共通する要因を除いた因果推定ではありません。
同一窓のID順位では角度と負のcosineは単調変換のため同じ情報です。
平均角度と平均負cosineでは、非線形変換の前後で平均を取る順序が異なる点に注意してください。
90度超の部分だけを使う従来の衝突強度`max(-cosine,0)`とも区別しています。
角度は方向の不一致であり、実際の個人報酬の犠牲や、不公平性を直接測定する指標ではありません。

[全推定方法・3種類の勾配定義の結果](diagnostics/cleanup_angle_burden_20261202/report.json)を
保存しています。欠損勾配を除外し、全ID・全窓で方向を定義できるエピソードのみを使用します。
角度の端点、各窓の角度と負cosineの順位一致、および入力・コードのSHA-256を確認しました。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m algorithms.GradientIntegration.diagnostics.analyze_cleanup_angles \
  --legacy-run algorithms/GradientIntegration/diagnostics/frozen_cleanup_legacy_100m_20261202_state_value \
  --final-run algorithms/GradientIntegration/diagnostics/cleanup_role_exchange_20261202/final_copy_checkpoint_values \
  --output algorithms/GradientIntegration/diagnostics/cleanup_angle_burden_recheck
```

## 役割交代・角度の持続・その後の報酬差（2026-12-02）

保存済みデータで「清掃担当になると角度が増し、離れると減る」「同じIDへの大きな角度の
持続が、その後の報酬不足と最終的な格差に関連する」を分けて検証しました。
実行前に出力した`protocol.json`の主条件は、local_pair、交代前後各200ステップ、
持続性は前半500ステップでの角度が各窓のID平均を上回った割合です。
交代事例は、清掃回数がID平均を上回る状態と平均以下の状態の、双方で持続する相互交代を
行動だけから選びます。複数候補は清掃移転量で選び、角度・報酬で選別しません。

finalの64エピソード中38エピソード・71交代では、離任IDの角度が平均78.69→47.55度、
着任IDが58.77→75.03度でした。変化の95%区間は離任が-31.14度
[-40.02,-21.95]、着任が+16.27度[7.99,22.29]です。
着任と離任の角度差の変化は+47.40度[34.56,59.49]、正方向の移転は59/71、
両IDの大小関係まで逆転したのは34/71、両IDがそれぞれ期待方向に変化したのは36/71です。
同一エピソード・同一IDペアの他時点との記述的比較でも移転が大きく、非正規化GAE・MC、
full_individual_vs_shared_teamでも平均移転は正でした。own_vs_shared_teamでは主GAEで
明確な移転を確認できません。前後各300ステップはfinalで3事例のみです。

後半500ステップの報酬不足を「後半のID平均報酬－自身の報酬」と定義し、各エピソード内の
7体の順位相関を計算しました。finalでは前半の角度持続率との相関平均は-0.038
[-0.092,0.016]、前半の報酬差・清掃量の順位を考慮した部分順位相関平均は0.052
[-0.022,0.119]でした。連続持続長でも明確な関連は確認できず、前半300/700ステップへの
変更や非正規化GAEでも主仮説の正の関連を確認できませんでした。一部の補助指標には
未補正で0を除く区間や逆向きの関連があるため、全条件の結果も保存しています。

前半持続率と最終報酬不足には弱い関連（相関平均0.174 [0.127,0.225]）がありました。
最終報酬には前半が含まれるため、これだけで後半の不足や補償の失敗を予測できたとは
解釈しません。角度の持続だけで介入すべき未補償の負担を識別できる根拠は得ていません。

信頼区間は収集バッチ単位の4000回bootstrap（final:8環境×8バッチ、legacy:4環境×8バッチ）
を主とし、エピソード単位の区間も併記しています。共有された正規化統計による依存を考慮します。
各方策1 checkpointに条件づけた探索的分析で、学習seed間の再現性や介入の因果効果は未検証です。
legacyのMC勾配とfinalのsaved_MC_rawは将来報酬を含むため、前半指標も事後的な関連です。
後半報酬を使用しない検証として扱えるのは、finalのnative 50-step GAEとその正規化版です。
legacyの交代は主条件7事例で、移転の区間は広く0を含みます。

[結果要約](diagnostics/cleanup_angle_hypothesis_20261202/analysis_summary.json)、
[全条件](diagnostics/cleanup_angle_hypothesis_20261202/report.json)、
[図](diagnostics/cleanup_angle_hypothesis_20261202/angle_hypothesis.png)、
イベント単位の`events.csv`とID単位の`individuals.csv`を保存しています。
Actor/Criticは更新せず、追加学習・軌跡収集も行っていません。

```bash
JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/gradient-integration-mpl \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m algorithms.GradientIntegration.diagnostics.test_cleanup_angle_hypothesis \
  --legacy-run algorithms/GradientIntegration/diagnostics/frozen_cleanup_legacy_100m_20261202_state_value \
  --final-run algorithms/GradientIntegration/diagnostics/cleanup_role_exchange_20261202/final_copy_checkpoint_values \
  --output algorithms/GradientIntegration/diagnostics/cleanup_angle_hypothesis_recheck
```

`python -m unittest algorithms.GradientIntegration.tests.test_cleanup_angle_hypothesis -v`
の6テストで、交代の角度差の符号、連続長、順位の調整、バッチbootstrap単位、前半特徴の
後半データ非参照、およびnative GAE・正規化が後半報酬を参照しないことを確認しました。

## legacyでの角度滞在率による候補検出（2026-12-03）

legacy Actorの既存32エピソード・7体・1000ステップを再集計しました。追加の学習・軌跡収集は
ありません。角度から候補を作る規則と、照合する行動・報酬のラベルを分離しています。
主条件は100ステップ窓、ID平均を上回る角度の集合H、直近L=5窓の滞在率>=0.8、
かつ現在もHにいることです。エピソードごとに履歴をリセットし、有効な5窓が揃うまで
判定しません。ノルムは両側>1e-10かつ各窓の対応ノルム中央値の1%以上、有効IDが3体以上、
角度の最大最小差が5度以上の窓を使います。欠測窓を非滞在として数えません。
これらの閾値は結果に合わせて最適化せず、実行前のprotocol.jsonに記録しました。

正解ラベルは「全10窓の8割以上で清掃回数がID平均を上回り、最終個人報酬がID平均未満」
です。L・候補閾値の感度分析でもこのラベルを固定します。該当は224個体エピソード中73件で、
今回は持続清掃を担った73件すべてで報酬も平均未満でした。したがってこのデータだけでは
補償済み・未補償の持続清掃を区別する性能は検証できません。

主条件の判定対象1344個体窓中、277個体窓を候補とし、198件（適合率71.5%、
バッチbootstrap 95%区間61.6–80.9%）が正解でした。現在Hにいるだけの条件は574件を選び、
適合率54.9%でした。同じ判定時刻・同じ人数で現在の角度上位を選ぶ条件の適合率は61.7%、
候補規則との差は+9.7ポイント（区間+5.8–14.4）です。同じ人数を有効IDからランダムに
選ぶ期待適合率は32.9%、現在HのID内でランダムに選ぶ場合は60.7%でした。
同数比較は滞在率検出器の判定時刻・人数に条件づけ、そこで選ぶIDの質を比較するものです。
タイミングそのものの優位性を独立に検証してはいません。

候補の77.6%で現在の清掃量も平均以上、79.4%で最終報酬が平均未満、59.2%で最終報酬が
0でした。これは繰り返し選ばれるIDをその都度数えた、時間に重みを置く評価です。
個体窓の再現率は45.2%。一度でも選ばれた個体エピソードは93件で、うち正解54件
（個体単位の適合率58.1%、73件の正解個体に対する捕捉率74.0%）でした。

L=3/5/7、滞在率0.6/0.8/1.0、3種類の勾配定義を記録しました。主L=5・閾値0.8では
他の勾配定義でも同数の現在角度上位より適合率が約9–10ポイント高くなりました。
長い履歴・高い閾値では精度が上がる一方、見逃しや遅延が増えます。L=7では700ステップまで
判定できず、L間で評価時刻も異なるため、単純に最適Lとは解釈しません。
主ノルム・角度差ゲートで除外された窓はなく、ゲートの実データ上の保護性能は未確認です。

legacyの角度は終端までのMC報酬と診断用価値推定を使用しており、オンライン性能ではなく
事後的な候補と固定負担の対応関係です。各方策1 checkpoint、32エピソードの条件付き結果です。
信頼区間は4環境ずつの収集バッチ8組を4000回再標本化し、同じIDの反復判定を保持します。
介入による負担分散・公平性改善・チーム報酬維持は検証していません。

[要約](diagnostics/legacy_angle_residence_20261203/analysis_summary.json)、
[全条件](diagnostics/legacy_angle_residence_20261203/report.json)、
[精度比較図](diagnostics/legacy_angle_residence_20261203/candidate_precision.png)、
[清掃量だけで選んだ例](diagnostics/legacy_angle_residence_20261203/behavior_selected_examples.png)、
`primary_ID_windows.csv`を保存しています。Actorのハッシュが元の値と一致することも確認しました。

```bash
MPLCONFIGDIR=/tmp/gradient-integration-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m algorithms.GradientIntegration.diagnostics.validate_legacy_angle_residence \
  --run algorithms/GradientIntegration/diagnostics/frozen_cleanup_legacy_100m_20261202_state_value \
  --output algorithms/GradientIntegration/diagnostics/legacy_angle_residence_recheck
```

`python -m unittest algorithms.GradientIntegration.tests.test_legacy_angle_residence -v`の6テストで、
履歴リセット・現在所属・ウォームアップ・欠測処理・角度差/ノルムゲート・同数比較・
収集バッチbootstrap単位を検証しました。

## 10ステップ窓と短い履歴の比較（2026-12-03）

窓を10ステップにすると、L=5・滞在率0.8では必要な履歴が50ステップになります。
元のGPU行動列をCPUで再生したところ報酬履歴が途中から一致しなかったため、同一軌跡と
見なす処理は中止しました。同じlegacy ActorをCPUで新しく32エピソード評価し、
その同一観測・行動・MC advantageから10ステップ窓と100ステップ窓を計算しています。
Actor・保存済み診断用価値推定器は固定し、学習していません。新しい軌跡の報酬Gini中央値は
0.387、Jain平均は0.659です。以前のGPU評価32エピソードとは別データです。

照合ラベルは両方とも100ステップ窓での清掃持続率>=0.8かつ最終報酬が平均未満とし、
72個体エピソードが該当しました。角度の窓を短くしても照合ラベルは変更しません。
ノルム・角度差ゲート、現在Hにいる条件、滞在率0.8、エピソードごとのリセットも共通です。

| 角度の窓 | L | 必要な履歴 | 固定負担ラベルへの適合率 |
| --- | ---: | ---: | ---: |
| 10 steps | 5 | 50 steps | 57.6% [48.4,68.6] |
| 10 steps | 10 | 100 steps | 62.8% [51.3,75.7] |
| 10 steps | 20 | 200 steps | 69.3% [55.7,83.1] |
| 100 steps | 5 | 500 steps | 70.4% [58.8,81.8] |

10×5でも同じ時刻・人数の現在角度上位選択52.0%より適合率が高く、履歴による差は
+5.6ポイント（paired batch bootstrap 95%区間+4.1～+7.1）でした。
ただし判定時刻・履歴時間・判定頻度が同時に変わるため、全期間の57.6%対70.4%を
窓幅だけの差とは解釈しません。同じ500/600/700/800/900/1000ステップ終端に揃えた
共通有効セルでは65.8%対70.3%、差は-4.4ポイント（区間-12.2～+3.2）です。
10ステップ窓の主ゲートは99.96%の方向を有効とし、5窓履歴も暖機後の99.81%で利用可能でした。
このゲートは推定の統計的信頼性を保証しません。

10×5は反復判定の機会が増え、72対象をすべて一度は選ぶ一方、全224個体エピソード中205件を
一度は候補にしました。個体単位の「一度でも候補になった」は精度のよい判定ではありません。
時間窓単位の適合率、持続時間、検出までの時間も区別して評価してください。
10×50（履歴500 steps）も補助条件として記録していますが、閾値・Lを最適化していません。

今回も将来報酬を含むMC角度の事後分析で、オンラインで50ステップ時点に検出できたという
意味ではありません。信頼区間は4エピソードずつ8収集バッチの4000回bootstrapです。
[比較要約](diagnostics/legacy_window_comparison_20261203/analysis_summary.json)、
[全比較](diagnostics/legacy_window_comparison_20261203/report.json)、
[図](diagnostics/legacy_window_comparison_20261203/window_comparison.png)を保存しています。
元の100ステップ主分析がコード変更後も完全一致することと、8つの検出・時刻整合テストを
確認しました。実計測に使用したコードは新しい計測フォルダの`measurement_source.py`に保存しています。

```bash
JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/gradient-integration-mpl \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_parallel_codegen_split_count=1 \
python -m algorithms.GradientIntegration.diagnostics.recompute_legacy_windows \
  --source-run algorithms/GradientIntegration/diagnostics/frozen_cleanup_legacy_100m_20261202_state_value \
  --output algorithms/GradientIntegration/diagnostics/my_paired_short_windows \
  --window 10 --fresh-paired

python -m algorithms.GradientIntegration.diagnostics.validate_legacy_angle_residence \
  --run algorithms/GradientIntegration/diagnostics/my_paired_short_windows \
  --output algorithms/GradientIntegration/diagnostics/my_short_window_detector --label-window 100

python -m algorithms.GradientIntegration.diagnostics.validate_legacy_angle_residence \
  --run algorithms/GradientIntegration/diagnostics/my_paired_short_windows/reference_100steps \
  --output algorithms/GradientIntegration/diagnostics/my_paired_long_detector --label-window 100

python -m algorithms.GradientIntegration.diagnostics.compare_legacy_window_sizes \
  --short-run algorithms/GradientIntegration/diagnostics/my_paired_short_windows \
  --long-run algorithms/GradientIntegration/diagnostics/my_paired_short_windows/reference_100steps \
  --output algorithms/GradientIntegration/diagnostics/my_window_comparison
```
