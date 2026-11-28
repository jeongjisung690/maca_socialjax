# MAPPOベースFCGrad（Clean Up）

**7体・共有Actor・β=0.7** の一段階FCGradと、MAEの学習済みActorを初期値にする二段階目のFCGradを実行できる。どちらもGuardは使わない。既存アルゴリズムのコード・設定は編集せず、このフォルダの実装だけで実行する。

## 負の保護水準を使う総報酬スコア適応混合（2026-11-22）

[提案書](../../../fcgrad_signed_protection_sigmoid.md)の負側を、
`FCGRAD_SIGNED_PROTECTION=true` の追加モードとして実装した。
`f(h)=tanh(log(3)*h/(2*H_score))` として、h>=0ではrho=rho_max*f、h<0ではrho=fとする。
**rho_max=0.5・H_score=18.7** を使う。
群分けは各IDのh>0／h<=0、rhoはサンプル変換後の群内平均、集約は件数比例。

2026-11-23に[提案手法用YAML](config/fcgrad_cnn_cleanup_separate_total_reward_signed_adaptive.yaml)を
**他のYAMLを継承しない単独設定**へ作り直した。学習・初期化・PPO・提案手法・評価・保存・環境の設定を
この1ファイルに明示している。既定値は `CRITIC_FORK_SOURCE=null`、`RESUME=null` であり、
seedを変えるだけでcheckpointなしに**0環境stepsから新規学習**を始める。
個人Criticと集団Criticを独立に初期化し、最初の1000 rollout更新（8環境×50steps×1000＝400,000環境steps）は
ActorとそのOptimizerを固定して両Criticのみを学習する。その後、提案手法によるActor更新を開始する。
warmupは総160M環境stepsに含む。

衝突時の負側の下限は `rho*(-g_ind dot g_col)`。
純粋な集団勾配による個人目的の一次低下を、その割合だけ許容する。
正側の下限と非衝突時の規則は維持し、非衝突の負側には下限0を使う。
通常RESUMEでのフラグ変更は拒否する。

```bash
# SocialJax/内から。新しいseedでもwarmup checkpointの事前作成は不要。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_total_reward_signed_adaptive SEED=40
```

SEEDの既定値は30。保存先とW&B名は `cleanup_total_reward_signed_adaptive_scratch_seed40_...` のように
seedを反映し、既存の共通warmupから分岐したrunと区別する。学習seedを変えても独立評価用のseedは固定する。
共通warmup checkpointを明示的に使う場合だけ `CRITIC_FORK_SOURCE=.../start.pkl` を指定し、
その実験用の `OUTPUT_DIR`・`WANDB_NAME` を指定する。既存runの継続には `RESUME=.../latest.pkl` と
対応する保存先を指定する。

`signed_other_conflict_*` に、衝突したh<=0群のrho・beta・beta>=0.95の割合と10区間の分布を記録する。
完走評価には最後の100行動のh/rhoを保存し、余裕ありと判断したのに最終不足が10以上残った頻度も記録する。
固定した旧方策の診断では、衝突したh<=0群の平均betaが0.670から0.796へ増えた。
新規14件と既存66件のテスト、7体環境での2400stepsのCPU動作確認が通過した。
2026-11-23の設定変更では関連15テストが通過し、新しいseedで0から開始して両Criticをwarmupし、
その間ActorとそのOptimizerを固定した後にActor更新へ移ることを短いCPU学習と保存checkpointで確認した。
初回160M学習 `xce0rs49` の独立test64エピソードでは、Team=2433.02、最低個人報酬=292.11、
Jain=0.987914、Gini=0.058494。同じwarmup・seed30の負側なしに対してTeamが12.0%、最低個人報酬が11.7%増えた。
3群seed40に対してはTeamが2.5%低く、最低個人報酬はほぼ同じで、公平性は良い。
学習seedは追加検証が必要。[初回学習の分析と推移図](diagnostics/signed_protection_xce0rs49_20261122/report.md)。
この初回runは共有Criticの共通warmupから独立Criticへ移行した条件であり、現在の既定値である
独立Criticを0から学ぶ条件とは初期化経路が異なる。比較時は区別する。
[実装内容・比較方法・診断の定義・検証記録](diagnostics/signed_protection_20261122/report.md)。

seed40の共通warmup分岐run `x5jtpvbr` は40MでTeam約0.47に留まった。
保存Actorと追加16エピソードの診断では、最終ReLU隠れ層が112,000観測全てで全ゼロになり、
観測によらない方策となってCNN・隠れ層への勾配が遮断されていた。
[診断結果・根拠・再実行方法](diagnostics/signed_protection_seed40_x5jtpvbr_20261123/report.md)。
対策候補の[tanh版YAML](config/fcgrad_cnn_cleanup_separate_total_reward_signed_adaptive_tanh.yaml)も
継承なし・0からwarmupする設定で用意した。`--config-name fcgrad_cnn_cleanup_separate_total_reward_signed_adaptive_tanh SEED=40`
で実行でき、保存名に`scratch_tanh`を含む。ACTIVATIONはActorと両Criticに共通。
7体・2400stepsのCPU動作確認で上流への非ゼロ勾配とwarmup・checkpoint復元を確認したが、
長時間学習での報酬改善は未検証である。
2026-11-24の[学習基盤の追加調査](diagnostics/seed40_foundation_audit_20261124/report.md)では、
提案手法を使わない集団目的のみ・従来FCGradの過去runにも同じReLU全死滅を確認した。
実際の開始checkpointでGAE・正規化・PPO勾配・集約・LP・Adamを独立計算と照合し一致したが、
死滅の根本原因は未特定。ReLU設定を維持したままミニバッチ別の活性と勾配を追う
`trace_actor_collapse.py`を用意した。実行方法と診断条件は上記レポートを参照。

## 総報酬スコアによる適応混合と個人Criticの事前調査（2026-11-22）

[提案書](../../../fcgrad_total_reward_score_adaptive_mixing.md)に従い、最初にCriticの入力・終端処理を確認し、
4つの既存checkpointを各32エピソードで評価した。
個人Criticには明示的な時刻・RNN状態の入力がなく、残り1ステップの相対価値のRMSは実測の8.7–15.7倍だった。
ただし、提案の残り時間補正は残り11–50ステップで4方策中3方策の不足判定を悪化させ、
大きな最終不足の見落としが最終盤に増える現象も今回の評価では確認できなかった。
まず補正なしを実装した。[調査結果・条件・生データ・再実行方法](diagnostics/total_reward_score_critic_20261122/report.md)。

`fcgrad_cnn_cleanup_separate_total_reward_adaptive` は、同じ環境・時刻の行動前累積報酬Cと、
収集時の個人Critic予測Vから `h=mean(C+V)-(C+V)` を計算する。
過去と将来の差を符号付きで足してから `max(h,0)` をrhoへ変換し、
各IDのサンプルをh>0／h<=0の2群に分ける。
群内rhoはサンプル変換後の平均、混合は既存の個人改善下限制約付きLP、集約は件数比例、同値時beta=0。
Cは実エピソード境界でリセットし、判定とrhoはPPO中に固定する。
割引Vを足した値なので、非割引の最終個人リターンの厳密な期待値とは区別する。

```bash
# SocialJax/内、通常のGPU環境から。共通warmupを利用する。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_total_reward_adaptive SEED=30
# 同じ尺度・混合・共通warmupで、Cのみを使う対照。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_total_reward_control SEED=30
```

初回設定は `rho_max=0.5, H_score=35.7, s=H_score/log(3)`。
最近の累積報酬差条件と尺度を揃えた指定値で、C+Vからの再較正ではない。
`FCGRAD_RHO_CALIBRATION=null` とし、対照にも同じ値を指定する（報告書のコマンド参照）。
`FCGRAD_ADAPTIVE_GROUPING=total_reward` と `FCGRAD_RHO_SOURCE=total_reward` は組で指定する。
従来の `cumulative_*` 群診断に加え、`total_reward_*` に符号付きhと個人Vの要約、
群ごとの個人勾配とAdam実変位の内積・負になる割合を保存する。
完走評価には正の報酬エピソードの `min_i(R_i)/mean_i(R_i)` も追加した。
通常RESUMEではモード変更を拒否する。
新規テストと既存の累積適応・適応混合・core・独立Criticの回帰確認、
7体・1000steps環境での2400学習stepsのCPU動作確認を実施した。
初回160M学習の結果は下記。

H=18.7の初回160M学習（W&B `ea5534m9`）を解析した。
最終64エピソードではTeam return=2172.98、最小個人報酬=261.61、Jain=0.98888。
3群案の2496.08／292.53／0.98482に対し、配分の公平性は保つが全体報酬が低かった。
Hの変更だけで差が解消する証拠は弱く、seed・Critic初期化・混合則を分離する対照が必要。
[初回学習の分析・推移図・固定方策のH比較](diagnostics/total_reward_adaptive_ea5534m9_20261122/report.md)。

## エピソード内の累積報酬差による適応混合（2026-11-21）

[提案書](../../../fcgrad_cumulative_reward_adaptive_gradient_mixing.md)の群別混合を
`fcgrad_cnn_cleanup.py` に追加した。共有Actor、独立Critic、元の報酬・GAE・PPOを使う。
行動前の非割引個人累積報酬Cを同じ並列環境内で比較し、
`h=max(mean_i(C)-C_i,0)` によって、各IDのサンプルを不足群(h>0)とその他群(h=0)に分ける。
Cはrolloutをまたいで保持し、実際のエピソード終了時だけリセットする。
保存したCから求める群とrhoはPPO全エポックで固定する。

群ごとの個人・集団PPOサロゲートを群内平均して微分する。
Advantageの正規化は元のミニバッチで行い、群内で正規化し直さない。
保護水準は `rho_max*tanh(ln(3)*h/(2*H))` を**サンプルごとに計算してから群内平均**する。
衝突時の個人端点はp_ind、非衝突時はg_ind、集団端点は未射影のg_col。
各群で既存の個人改善下限制約付きLPを解き、既定では**全ID・全群のサンプル数に比例して**集約する。
提案書の指定に従い、集団改善が同値ならbeta=0。空群は集約から除外する。
追加の `FCGRAD_CUMULATIVE_AGGREGATION=balanced` では、不足群全体とその他群全体を50:50で集約する（下記）。

```bash
# SocialJax/内から。現在の既定rho_max=0.5、両側適応、共通warmupから開始。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_cumulative_adaptive SEED=30
```

初回の **H=17.85714285714286、s=16.254271904050672** は、成功した片側50%混合の
seed30/40の最終Actorを固定し、各32エピソード・1000stepsを新たに収集して算出した。
専用の評価seed810030を共通使用し、正の行動前不足量211,099件の中央値をプールした値である。
学習履歴全体の中央値ではなく、固定した最終方策の分布から得た初回の尺度であり、
Hは全学習・全seedで固定する。[算出条件とcheckpointのSHA-256](diagnostics/cumulative_rho_calibration_20261121.json)。
rho(H)=rho_max/2、h=0では0、大きな不足ではrho_maxへ飽和する。
初回のrho_max=1.0から、現在の設定は0.5に変更している。

再算出には次を使い、既存JSONを上書きしない新しい出力名を指定する。

```bash
python algorithms/FCGrad/calibrate_cumulative_rho.py \
  --checkpoint algorithms/FCGrad/runs/cleanup_separate_relax_low_seed30/final.pkl \
  --checkpoint algorithms/FCGrad/runs/cleanup_separate_relax_low_seed40/final.pkl \
  --episodes 32 --evaluation-seed 810030 --output /tmp/cumulative_rho_calibration.json
```

| 設定名 | 群分け | rhoの入力・H |
| --- | --- | --- |
| `fcgrad_cnn_cleanup_separate_cumulative_adaptive` | ID × 累積不足の有無 | サンプルの累積不足・H=17.8571 |
| `fcgrad_cnn_cleanup_separate_cumulative_adaptive_initial` | 同上 | 初期価値差・H=0.8297653。同じIDの2群に同じrho |
| `fcgrad_cnn_cleanup_separate_cumulative_adaptive_ungrouped` | IDのみ | 初期価値差・H=0.8297653 |

3条件とも現在のrho_max=0.5、beta=0の同値規則、総160M steps、seed別の共通warmup、その他のPPO設定を揃える。
下の従来の `_separate_adaptive` は同値で最大betaを選ぶ規則を維持している。
厳密な今回の比較には、表の同値規則を揃えた3条件を使う。
`FCGRAD_ADAPTIVE_GROUPING=none/cumulative`、`FCGRAD_RHO_SOURCE=initial/cumulative`、
`FCGRAD_ADAPTIVE_TIE_BREAK=collective/individual` で設定し、通常RESUMEでは変更を拒否する。
既存runの途中から設定を変えて再開せず、同じ共通warmupから各条件を開始する。

不足群が少数になるときの寄与低下を検証するため、50:50用設定
`fcgrad_cnn_cleanup_separate_cumulative_adaptive_balanced` を追加した。
**rho_max=0.5、H=35.7** は70M付近で公平性が崩れた件数比例runと揃え、集約方法だけを変更する。
H=35.7は初回の較正値17.8571に対する実験上の指定値であり、再較正した値ではない。

各ID・群の調整済み方向を `d[i,k]`、件数を `n[i,k]` とすると、
各群全体の方向を `D[k]=sum_i(n[i,k]*d[i,k])/sum_i(n[i,k])` とし、
`bar_d=0.5*D[deficit]+0.5*D[other]` とする。
**IDごとに50:50とする方式ではない**。群内ではIDの件数比を保つ。
片方の群が空のミニバッチでは存在する群に重み1を割り当てる。
例えば不足:その他が1:6でも、両群が存在すれば全体の集約重みは0.5:0.5になる。
群内PPO勾配、rho、LP、Criticの更新は件数比例方式と共通である。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_cumulative_adaptive_balanced SEED=30
```

保存先とW&B名は `aggbalanced_seed30_rho0.5_H35.7` を含み、従来のrunと区別する。
件数比例の対照実験も同じ設定に `FCGRAD_CUMULATIVE_AGGREGATION=count` を付けて開始できる。
この場合は保存名も `aggcount` に変わる。既存checkpointの通常RESUMEで集約方法の変更は拒否し、
共通warmupからの分岐では変更できる。設定を持たない旧checkpointは件数比例として扱う。

| 主なログ | 意味 |
| --- | --- |
| `cumulative_{deficit,other}_sample_fraction` | PPOミニバッチ内の群のサンプル比率 |
| `cumulative_{deficit,other}_aggregation_weight_mean` | 各ミニバッチで実際に使った集約重みの平均。50:50でも片側空群があると0.5から変わる |
| `cumulative_group_aggregation_weight_mean` | ID × 群の実際の集約重みの平均 |
| `cumulative_{deficit,other}_{rho,beta}_mean` | 非空の群における平均保護水準・混合率 |
| `cumulative_{deficit,other}_{pre,post}_violation_rate` | 群内調整後／共有集約後の個人改善下限制約違反率 |
| `cumulative_{pre,post}_margin_min` | 各段階の最小制約余裕。FP32許容誤差前の生の値 |
| `cumulative_agent_i_{deficit,other}_*` | ID別・群別の件数、rho、beta、内積、余裕、違反率 |
| `cumulative_rollout_*` | rollout開始・終了時C、最初のh、サンプルrhoの平均・最大など |

違反率は非空の群×更新を単位とし、空群を分母に含めない。空群の平均値は0として記録する。
`pre_dot/post_dot` は `g_ind,G・d_G` / `g_ind,G・bar_d`、
余裕はそれぞれから `rho_G*(g_ind,G・u_G)` を引いた値。
違反の判定には `2e-6*(||g_ind,G||*||方向||+|下限|)` の相対FP32許容誤差を使う。
集約後の診断はEntropy・clipping・Adamより前。既存のAdam実更新の集団内積も引き続き保存する。
集団内積の比較対象は両方式とも元のサンプル平均の集団目的とする。
通常の衝突率・勾配ノルムも従来どおりサンプル数で平均し、集約重みとは区別する。
群内の局所制約から、集約後・Optimizer後の個人改善やエピソード公平性の保証は導けない。

## 個人改善の下限を設ける適応混合（初回rho_max=1.0）

`fcgrad_cnn_cleanup_separate_adaptive` は、衝突時・非衝突時の両方で、個人改善の下限を
満たす範囲で集団勾配との内積が最大になる混合を選ぶ。初回設定は次のとおり。

```text
h = mean(V_ind) - V_ind[i]
rho(h) = rho_max * tanh(ln(3) * max(h,0) / (2*H))
rho_max = 1.0
H = 0.8297653198242188
s = H/ln(3) = 0.7552849429985672
```

これは `rho_max*(2*sigmoid(max(h,0)/s)-1)` と同じ式で、h<=0では0、h=Hでは0.5、
大きな不足では1へ飽和する。rhoは**個人改善の保持下限**であり、勾配を混ぜる係数betaそのものではない。
価値差とrhoはrollout開始時の固定初期状態集合で算出し、そのrollout内の全PPO更新で固定する。

端点uは衝突時にp_ind、非衝突時にg_indとし、集団側端点には未射影のg_colを使う。
`d=(1-beta)*u+beta*g_col`、`0<=beta<=1` の中で、
`g_ind・d >= rho*(g_ind・u)` を満たし、`g_col・d` を最大にするbetaを解析的に選ぶ。
衝突時の通常の非退化ケースでは `beta=(1-rho)*||p_ind||^2/(||p_ind||^2-g_ind・g_col)`。
実装はepsilonで保護した射影端点の内積を直接使う。集団目的が同値なら最大の実行可能betaを選ぶ。
ゼロ勾配にも対応するが、非衝突時の集団目的の傾きが反転する境界では選択が不連続になり得る。

Hは成功した片側50%混合のseed 30/40のログをまとめ、warmup後の正の価値差279,107件の
中央値から固定した。衝突の有無による抽出はしていない。
[算出記録](diagnostics/adaptive_rho_calibration_20261120.json)に各seedの中央値・件数・ログのSHA-256を保存した。
再算出用は `calibrate_adaptive_rho.py --run-dir ... --run-dir ... --output 新しいJSONパス`。
学習中にHを再推定する処理はない。

SocialJaxディレクトリから実行する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_adaptive SEED=30
```

| 設定名の末尾 | 調整する範囲 |
| --- | --- |
| `_adaptive` | 衝突・非衝突の両方（初回） |
| `_adaptive_conflict` | 衝突のみ |
| `_adaptive_nonconflict` | 非衝突のみ |
| `_adaptive_control` | 元FCGradの方向を使い、適応混合候補の診断だけ計算 |
| `_adaptive_low50` | 成功した片側50%混合の比較条件 |

いずれも接頭辞は `fcgrad_cnn_cleanup_separate`。同じseedの共通warmup、独立Critic、
`BETA=0.85`、総160M stepsを揃える。BETAは非衝突時の元FCGradを使う条件だけに適用し、
適応混合のbetaは各勾配対から解く。既存の片側50%設定にはBETAが異なるものがあるため、
この比較では専用の `_adaptive_low50` を使う。

診断は `adaptive_{group}_*` に衝突/非衝突と価値の高低ごとのrho、候補beta、個人改善下限、
候補方向・適用方向の内積、制約違反率、適用率を記録する。空群の平均は0。
`candidate_*` は適用しない分岐でも計算した候補の値で、`actual_*` は選択後の個体別方向の値。
非衝突時には集団端点の実行可能率・個人端点の集団改善が大きい割合・集団目的の近似同値率も記録する。
個体別h/rho/beta、共有方向とAdam実更新の集団内積も保存する。

下限が保証するのは集約前の局所的な一次改善であり、共有Actorの平均・Entropy・Adam後の
個人改善やエピソード公平性は別途評価する。固定lambda緩和・旧sigmoid混合・G1・共有集約補正・
目的切替との併用は拒否する。通常RESUMEではmode/rho_max/Hの変更を拒否する。

## 射影済み集団端点：高価値側固定・低価値側シグモイド混合

`fcgrad_cnn_cleanup_separate_projected_sigmoid_low` は、集団側の端点を原FCGradの
高価値側射影 `p_col=g_col-(g_ind・g_col)/||g_ind||^2*g_ind` にする追加実験。
個人側の端点は従来の `p_ind=g_ind-(g_ind・g_col)/||g_col||^2*g_col`。
衝突時の方向は次のとおり（分母は既存FCGradと同じepsilonで保護する）。

- `h<=0`：`d=p_col`。
- `h>0`：`d=w*p_ind+(1-w)*p_col`、`w=2*sigmoid(h/s)-1=tanh(h/(2*s))`。
- 非衝突時：従来どおり `(1-beta)*g_ind+beta*g_col`。

```bash
# SocialJax/から。前回の9g1l072aと同じs=1、h0=0、beta=.85、共通warmup。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_projected_sigmoid_low SEED=30
```

`FCGRAD_CONFLICT_MODE=projected_sigmoid_low`。既定は `FCGRAD_SIGMOID_SCALE=1.0`、
`FCGRAD_SIGMOID_CENTER=0.0`。Actor・両Critic・PPO・seed別warmupは下記の両側版から継承し、
出力先とW&B名を `cleanup_projected_sigmoid_low_seed...` に分ける。
収益差と係数はrollout開始時に固定し、個体別に調整してから平均する。
前回runの学習済み状態をRESUMEで変更せず、同じ共通warmupから新規に開始する。

**h=0はp_colそのもの**。正のhが増えるにつれてp_colからp_indへ方向を移す。
通常のsigmoidはh=0で係数0.5になるため、正側を0〜1へ写し直した係数を使う。
コードでは境界付近の桁落ちを避けて `tanh(max(h,0)/(2*s))` を計算する。
固定した勾配端点に対し、方向はh=0でも連続となる。
このモードでは境界を0に固定するため `FCGRAD_SIGMOID_CENTER=0` を必須とする。
端点の勾配を正規化せずに線形混合して方向を調整する。混合係数と実際の角度の割合は異なる。
従来の「片側50%混合」は未射影の集団勾配を混ぜるため、同じ混合係数でも別の更新則になる。

| h（s=1） | p_indの係数w | p_colの係数1-w |
|---:|---:|---:|
| 0以下 | 0 | 1 |
| 0.5 | 0.245 | 0.755 |
| 1 | 0.462 | 0.538 |
| 2 | 0.762 | 0.238 |
| 3 | 0.905 | 0.095 |

このモードで `w(H)=0.9` にする尺度は `s=H/ln(19)`。
下記の元のsigmoid版で用いる `H/ln(9)` とは異なる。

既存の `sigmoid_*` 診断を引き継ぐ。係数ログは**実効係数**で、`h<=0` では常に0を記録する。
`sigmoid_high_conflict_weight_mean=0` は射影済み集団端点100%を意味する。
`sigmoid_{group}_collective_progress_fraction` は引き続き未射影の集団勾配単独を基準にした
実際の内積比で、係数 `1-w` と同じ値になるとは限らない。

射影の直交性が成り立つ局所ペアでは、低価値側の内積は
`g_ind・d=w*||p_ind||^2`、`g_col・d=(1-w)*||p_col||^2` となり両方非負。
h<=0の `g_ind・d` は0。これは集約前・Entropy/Adam前の推定勾配に対する一次条件であり、
共有Actorの実変位やエピソード内公平性は引き続き別に評価する。
通常の再開は同じ設定で `RESUME=... CRITIC_FORK_SOURCE=null` を指定する。

## 収益差による両側シグモイド混合

ルートの `fcgrad_sigmoid_gradient_mixing.md` に対応する実験設定は
`fcgrad_cnn_cleanup_separate_sigmoid`。衝突時は低価値側・高価値側の両方で、
`h_i=mean(V_ind)-V_ind[i]`、`w_i=sigmoid((h_i-h0)/s)`、
`d_i=w_i*p_ind[i]+(1-w_i)*g_col[i]` を使う。`p_ind` は個人勾配を集団勾配の
法平面へ射影した方向で、集団側の端点は**未射影の集団勾配**。
非衝突時は従来どおり `(1-beta)*g_ind+beta*g_col`。個体別に調整してから共有Actorへ平均する。

専用設定は、既存の低価値側50%混合の完了runに合わせて、β=0.85、分離Critic、
`per_head_minibatch` 正規化、50-step rollout、1000 rolloutのCritic warmup、160M stepsとする。
既存の低価値側設定ファイルには後の実験によるβ=1.0の変更があるため、専用設定でβを明示している。
個人価値は同じ固定初期状態集合での**個人Critic**の予測から求め、
収益差・係数をrollout開始時に一度だけ計算し、全PPO epoch・ミニバッチで固定する。
衝突判定と射影は各ミニバッチの現在の勾配で再計算する。

```bash
# SocialJax/から実行。s=1.0は起動例であり、校正済みの推奨値ではない。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_separate_sigmoid \
  SEED=30 FCGRAD_SIGMOID_SCALE=1.0
```

`FCGRAD_SIGMOID_SCALE` は必須の正の尺度sで、未指定なら学習前にエラーにする。
原報酬の価値差と同じ単位で指定する。個人側を90%にする差をHとする場合は
`s=H/ln(9)`。`FCGRAD_SIGMOID_CENTER=0.0` が今回の基準で、中心を変える実験は別条件として扱う。
校正用runから尺度を決め、比較するseed間で同じsを使う。学習中の自動的な尺度変更は行わない。
出力先とW&B名にはseed・s・h0を含める。

ウォームアップの入力は既定で
`algorithms/FCGrad/runs/cleanup_collective_mappo_adv_seed${SEED}/start.pkl`。
`SEED=40` ではseed 40の入力へ自動的に切り替わる。既存の共有Critic warmupの境界から、
Actor・集団Critic・optimizer・環境・乱数状態を継承し、個人Criticを複製して開始する。
別の共通入力を使う場合は `CRITIC_FORK_SOURCE=...`、新規初期化からなら
`CRITIC_FORK_SOURCE=null` を指定する。既存の学習済みrunへの通常のRESUMEで更新則を変更することはできない。
シグモイドモード・尺度・中心はcheckpoint照合対象。同条件の再開では同じs・h0を指定し、
`RESUME=... CRITIC_FORK_SOURCE=null` とする（新規forkと再開は併用しない）。

診断は `training.jsonl` とW&Bへ記録する。以下の `group` は
`conflict`、`low_conflict`（h>=0）、`high_conflict`（h<0）。

| ログ | 意味 |
|---|---|
| `sigmoid_value_gap_agent_i`, `sigmoid_weight_agent_i` | 固定した個体別h・w。配列もローカルJSONLに保存 |
| `sigmoid_conflict_rate_agent_i` | 個体別の衝突頻度。h・wの衝突条件付き分布の集計にも使える |
| `sigmoid_{group}_rate` | 全エージェント・PPOミニバッチに占める当該グループの割合 |
| `sigmoid_{group}_{weight,value_gap}_mean` | 当該グループ内の平均混合係数・収益差 |
| `sigmoid_{group}_{individual,collective}_gradient_norm_mean` | 当該グループ内の勾配ノルム平均 |
| `sigmoid_{group}_{individual,collective}_dot_direction_mean` | 集約前の個体別勾配と調整方向の内積平均 |
| `sigmoid_{group}_collective_progress_fraction` | `sum(g_col・d_i)/sum(||g_col||^2)`。勾配ノルムで重み付けした集団改善成分 |
| `sigmoid_{group}_individual_negative_rate` | 個人勾配との内積が相対FP32許容誤差を超えて負になる割合 |
| `mean_collective_dot_direction` | 平均集団勾配と、平均した更新方向の内積 |
| `collective_dot_actual_step` | 平均集団勾配とEntropy・clip・Adam後の実変位の内積 |
| `any_zero_agent_episode_fraction` | 報酬ゼロの個体を1体以上含むエピソードの割合。学習・独立評価に記録 |

条件付き平均は全epoch・ミニバッチの件数に基づいて計算する。空グループは割合・統計とも0なので、
平均を見る際は割合も確認する。warmup中の勾配診断は0で、h・wはその期間も記録する。
従来の `fcgrad_*_relaxation_rate` は固定lambda緩和用で、このモードでは0。
`UPDATE_DIAGNOSTICS=true` が専用設定の既定値で、実変位・surrogate変化も記録する。
KL制限を追加した場合、実変位ログはrollout末尾のKL縮小前のミニバッチ更新を表す。
公平性の比較には、従来のepisode-wise Jain・Gini・最低個人報酬とゼロ報酬指標を使う。

混合以外の変更を重ねないよう、固定lambda緩和、`FCGRAD_MIX!=1`、G1、
集約後補正、目的の途中切り替えとの併用は拒否する。従来モードの既定値は
`FCGRAD_CONFLICT_MODE=branch` のまま。

## 共有Actor：Team・不足分の2制約による最小補正

ルートの `fcgrad_shared_actor_aggregation.md` に対応する比較設定。SocialJaxディレクトリから実行する。

```bash
# FCGrad＋単純平均（補正なし。同じ勾配診断を記録）
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_shared_mean
# 平均未満の個体へ等重み
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_shared_equal
# 平均からの不足分に比例する重み
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_shared_shortfall
```

`SHARED_ACTOR_AGGREGATION` は `none`（従来動作）、`mean`（単純平均の対照）、`equal`、`shortfall`。既存の個体別FCGrad調整と平均 `d0=mean_i d_i` を維持し、その後に `g_T・d>=0`、`(g_L-g_T)・d>=0` を満たす最も近い方向へ射影する。両方を満たす方向はそのまま使う。制約の有効集合を列挙して解き、ほぼ逆向きの勾配には直交基底を使う。ゼロ勾配は制約を課さず、`S=0` ならTeam制約だけを使う。

`J_i` は、**現在のActorを固定して収集したrollout内の完了エピソードの元の個人収益**の平均から推定する。`s_i=max(mean(J)-J_i,0)` とし、shortfall版は `w_i=s_i/sum(s)`、equal版は厳密に平均未満の個体に等重みを付ける。重みは全PPO epoch・ミニバッチで固定する。従来のFCGrad分岐判定（固定初期状態の個人価値比較）は維持し、この収益重みは集約後の公平性制約に使う。

制約用には、個人iのAdvantageを**全エージェントjの方策項**へ適用したPPO surrogateの勾配 `g_i` を追加計算する。時刻・環境サンプルでは平均し、行動するエージェントについては総和を取る。個人ごとにclipしたsurrogateを微分してから `g_T=mean_i g_i`、`g_L=sum_i w_i*g_i` とする。符号の異なるAdvantageを混ぜてからclipする処理は使わない。`g_T` は目的の対応を保つため個人勾配の平均とし、既存の独立した集団価値head由来の `g_col` はFCGrad候補方向の計算に引き続き使う。全目的で共通のrollout標準偏差を使い、個人別の標準化や中心化とは併用しない。

3設定はActor・Critic・PPO・評価・seed・Entropyをそろえ、出力先はモードとseedで分ける。各rolloutで8本の1000-stepエピソードを取り、`NUM_STEPS=1000`、`NUM_MINIBATCHES=80` とする。元の50-step版と同じミニバッチサイズ100、環境step当たりのOptimizer更新回数を維持する。Critic warmupは50 rollout＝0.4M環境steps＝8000ミニバッチ更新、総学習量は160M環境steps。収集長の変更によりActor更新までの間隔・rollout共通正規化・シャッフル範囲は元の50-step版と異なるので、**上記3設定を相互比較**する。初期比較ではEntropy係数0、G1・目的切替・KL制限なし。Entropyを指定した場合は射影後に加算する。

不完全なエピソードを別の方策のデータと混ぜないため、このモードは収集長がエピソード長の整数倍で、毎rolloutに2本以上の完了エピソードを含む設定に限定する。通常のcheckpoint再開でもモード変更を拒否する。state-priority用の別trainerとの併用は対象外。

以下は `UPDATE_DIAGNOSTICS` の値によらず記録する。率と通常値は全epoch・ミニバッチの平均、`_min` は最小値。warmup中の勾配関連ログは0。各収益推定・重みはwarmup中も記録する。

| ログ | 意味 |
|---|---|
| `aggregation_return_agent_i`, `aggregation_weight_agent_i` | 完了エピソードからの収益推定と固定重み |
| `aggregation_estimation_episodes`, `aggregation_shortfall_sum` | 推定に用いた本数、元の不足分の総和S |
| `aggregation_fairness_active` | `S>0` のとき1 |
| `aggregation_projection_rate` | 最小補正が発動した率（mean対照は0） |
| `aggregation_d0_norm`, `aggregation_d_star_norm`, `aggregation_correction_norm` | 補正前・後・補正量のノルム |
| `aggregation_team_gradient_norm`, `aggregation_fairness_gradient_norm` | 制約法線 `g_T` と `g_L-g_T` のノルム |
| `aggregation_{team,fairness}_dot_{d0,d_star,optimizer_input,actual_step}` | 補正前・後、Entropy加算後、Adam実変位との内積（各 `_min` も記録） |
| `aggregation_{team,fairness}_violation_{d0,d_star,optimizer_input,actual_step}_rate` | 内積が `-2e-6*||normal||*||direction||` 未満の率 |

`fairness` の内積が非負であることは、shortfall版では二乗不足分、equal版では不足分総和の局所的な非増加条件に対応する。公平性制約が無効の更新では、その内積・違反率は0。mean対照ではshortfall重みを診断に使い、両制約を補正せず測定する。チーム総収益・Jain指数・最低個人収益は既存の独立評価に記録する。

制約は共通尺度の割引GAE・clipped PPO勾配推定値に対する一次条件であり、非割引エピソード収益そのものの保証ではない。Adamの実変位は制約を破ることがあり、実変位を再射影しない。任意の `ACTOR_KL_LIMIT` を有効にした場合、実変位ログはrollout末尾のKL縮小前のミニバッチ更新を表す。長期的な公平性・性能は別途評価する。

## Actorパラメータ非共有の比較

`ACTOR_PARAMETER_SHARING=false` は、各エージェントに専用のCNN Actor・Adam状態・学習率カウンタを持たせる。各Actorは従来と同じローカル観測だけで行動し、Criticは引き続き全員の観測を使う集中Criticである。`CRITIC_MODE=separate` は個人目的と集団目的のCriticの分離を意味し、Actorの非共有とは独立した設定。

```bash
# SocialJax/から。従来の集中multi-head Critic・共通Advantage尺度を維持。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_nonshared

# 同じActor非共有基盤の集団目的のみの対照。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_nonshared_collective

# 既存のseparate_fcgradと同じCritic・正規化に合わせる場合。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_separate_nonshared
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_separate_nonshared_collective
```

`g_ind[i]` と `g_col[i]` はActor iのパラメータに関して計算し、ペアごとのFCGrad方向 `d[i]` を**平均・総和・Nによる除算なしでActor iに適用**する。Entropyは各Actorのサンプル平均から計算し、global-norm clippingとAdamもActorごとに実行する。各CNN層を含む全Actorパラメータが非共有で、同じ構造のActorを独立した初期化キーで生成する。パラメータ数・Optimizerメモリは共有版より増え、同じseedでも共有版と同一の初期方策・学習軌跡にはならない。Criticと環境の初期化キー・学習予算・warmup・評価方法は維持する。

これにより共有Actorへの集約に由来する交差項 `g_col[i]・d[j] (i != j)` を除ける。これは**集約による再衝突の除去**であり、性能や公平性の改善保証ではない。Entropy加算・Adamの座標別スケーリングや将来の方策変化によって、実更新と集団勾配の内積が負になる可能性は残る。以下をwarmup以外の各ミニバッチで記録する（warmupは0）。

- `nonshared_collective_dot_direction` / `_min`：`g_col[i]・d[i]` のエージェント平均／最小値。
- `nonshared_collective_dot_optimizer_input` / `_min`：Entropy加算後、clip/Adam前の上昇方向との内積。
- `nonshared_collective_dot_actual_step` / `_min`：Adam後の実変位との内積。
- `nonshared_collective_negative_{direction,optimizer_input,actual_step}_rate`：各段階で内積が負の割合。ほぼ直交したFP32計算の誤差を除くため、`-1e-6*||g_col[i]||*||step[i]||` 未満を数える。

通常値と率はrollout内の全epoch・ミニバッチの平均、`_min` は全更新・全エージェントの最小値。任意の `ACTOR_KL_LIMIT` を使う場合、`actual_step` はrollout末尾のKL縮小前の値である。`mean_collective_dot_direction` は非共有時に `mean_i dot(g_col[i],d[i])` を表す。既存の `collective_dot_*` はエージェント平均surrogateの勾配（独立ブロックでは `g_col[i]/N`）との内積を表す。既定の比較ではG1とKL制限を使わない。

元の共有版に対する比較は `fcgrad_cnn_cleanup` 対 `fcgrad_cnn_cleanup_nonshared`、separate基盤なら `fcgrad_cnn_cleanup_separate_fcgrad` 対 `fcgrad_cnn_cleanup_separate_nonshared` を同じseed群で実行する。集団目的のみの対照と合わせ、共有の有無とFCGradの有無の両方を比べる。Team return、公平性、ゼロ報酬率と、要求方向・実変位での負の内積率を確認する。既存のrelax設定を調べる場合も `ACTOR_PARAMETER_SHARING=false` と専用の `OUTPUT_DIR` / `WANDB_NAME` を指定できる。

初回は事前学習なし、再開は同じ設定の完全checkpointを `RESUME=.../latest.pkl` で指定する。Actor重み・Adam状態・stepには先頭エージェント軸があり、共有／非共有を跨ぐ通常のRESUMEは拒否する。旧checkpointの設定省略は共有版として扱う。非共有モードでは既存の共有Actor用MAE初期化、`CRITIC_FORK_SOURCE`、共有Actor用G1は未対応。`*_actor.pkl` も先頭エージェント軸を保持するので、既存の共有Actor専用可視化ツールにそのまま渡せない。評価にはこの実装の非共有対応 `make_evaluation` を使う。`actor_optimizer_steps` は各Actorが共通に実行した更新回数（N倍ではない）。

## FCGradから5M後にTeam目的のみへ切り替える比較

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_team_after5m
```

κ=nullのrun `c22a3e18` と同じ条件（seed 30、corrected観測、Critic warmup 1000 rollout＝0.4M、Entropy係数0.01、総160M steps）で開始する。5M到達までFCGradを適用し、その次のrolloutのPPO更新から `mean_i g_col[i]` の集団目的のみを使う。warmupも5M・160Mのカウントに含む。個人勾配はActorの要求方向から外れるが、multi-head Critic、Advantageの共通正規化、Entropy、clip、Adam状態、学習率スケジュール、環境・乱数状態は維持する。G1は無効。

`COLLECTIVE_AFTER_ENV_STEPS` が切替境界（既定nullで切替なし）。境界での評価後に、完全状態の `switch.pkl` とActorの `switch_actor.pkl` を保存する。これはFCGradを5Mまで学習した状態で、次の更新からTeam目的のみになる。`train/actor_collective_only` は実際にそのrolloutの更新で使った目的を0/1で記録する。通常のRESUMEでは切替予定も一致させ、目的を黙って変更しない。過去runとは条件を揃えた独立実行であり、GPU上の過去の学習軌跡との完全一致を保証する比較ではない。

同じ学習基盤で最初のActor更新から集団目的のみを使う場合は、`--config-name fcgrad_cnn_cleanup_collective` を指定する。warmupは1000 rolloutに固定し、G1と目的の途中切替は無効。完全に同じwarmup状態から比較する場合は、Actor更新回数0のwarmup checkpointを明示的に分岐し、元の状態・設定・SHA256と目的変更を記録する。通常のRESUMEの目的一致チェックは維持する。

## G1：集約後のFCGradにTeam改善成分を確保する

`config/fcgrad_cnn_cleanup_g1.yaml`は、提案書の最小構成G1を**事前学習なし**で実行する。

```bash
# SocialJax/から。G1_KAPPA=0でも射影は有効。nullだけが従来FCGrad。
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_g1 G1_KAPPA=0.5 SEED=30
```

各ミニバッチでエージェント別FCGrad→平均集約を行い、全Actorパラメータに対して
`d_star = d_FC + max(kappa*||g_T||^2 - dot(g_T,d_FC), 0)/||g_T||^2 * g_T`
を適用する。κは固定で、0、0.5、1.0を最初の比較対象とする。適応的な性能下限、公平性Critic、G2/G3、Guardはこの段階では導入しない。

**勾配尺度の規約：** 既存の`g_col[i]`は個体iの行動とTeam**平均**Advantageから作る。G1のTeam合計surrogateは、時刻・環境サンプルで平均し、行動するエージェントについて**総和**を取る。Team合計Advantageは`N*A_col`なので、共有Actorの`g_T = N*sum_i g_col[i] = N^2*mean_i g_col[i]`となる。Teamだけの独立したAdvantage標準化はせず、従来FCGradと同じrollout共通標準偏差を使う。厳密な非割引Team returnの勾配ではなく、既存の割引GAE・clipped PPO surrogateの推定勾配に対する制約である。κの数値はこの和・平均規約に依存する。

射影はEntropy、global-norm clipping、Adamより**前**に適用する。G1設定は`ENT_COEF=0`として`d0=d_FC`を検証する。Entropyを有効にする場合は射影後に加算されるため、その寄与も含めたOptimizer入力の内積を別に記録する。Adamの実更新が射影条件を保つ保証はない。`G1_MIN_TEAM_NORM`以下の小ノルムでは射影を保留し、発生率を記録する。κ=1でもTeam勾配に直交するFCGrad成分は残るため、集団目的のみの更新と同一にはならない。

**対応をそろえた短期比較：** 各seedで同じ初期Actor・CriticからCriticのみを10 rollout学習し、その完全状態から5条件へ分岐する。全条件でEntropy係数0、KL上限なし、Guardなし。集団目的のみの`collective`は同じ集中Critic・共有Actor・共通Advantage尺度を使う既存対照で、別ファイルのMAPPO実装そのものではない。

```bash
python algorithms/FCGrad/run_g1_study.py \
  --output algorithms/FCGrad/diagnostics/my_g1_study \
  --seeds 30 31 32 --updates 500 --eval-every 100 \
  --episodes 8 --test-episodes 64
```

現設定では各条件20万steps、5条件×3seedで300万stepsに、共通warmup 12,000stepsと評価stepsを別途要する。元の`TOTAL_TIMESTEPS=160000000`に対する学習率スケジュールを保ち、`--updates`だけで短期実験を停止する。新しい出力先にのみ保存し、既存runを上書きしない。`--entropy-coef`は全条件に同じ値を指定する。CPU用の意図的な小実験は、解決済みYAMLを`--config`で渡して学習サイズを小さくし、`--allow-cpu`を指定する。

出力は`protocol.json`（尺度・予算・seed・ソースSHA-256）、`source/`（実行時コード）、seedごとの共通`warmup.pkl`、各条件の`training.jsonl`・`evaluations.jsonl`・`final.pkl`・独立最終評価の`confirmation_*.npz`、全体の`summary.json`・`learning_curves.png`。途中評価と最終評価は別seedで、最後の学習stepを採用する。最終評価によるモデル選択はしない。`summary.json`では評価エピソードのばらつきと学習seed間のばらつきを区別する。

G1では以下を`UPDATE_DIAGNOSTICS`の値によらず記録する。率・通常の内積はrollout内のミニバッチ平均、`_min`は全epoch・全ミニバッチの最小値である。warmup中のG1値は0で、`warmup`フラグにより区別する。

| ログ | 意味 |
|---|---|
| `g1_team_dot_d0`, `g1_team_dot_d_star`, `g1_required_dot` | 射影前・射影後の内積と要求下限 |
| `g1_constraint_margin_min`, `g1_projected_violation_rate` | 最小の制約余裕とFP32許容誤差を超えた違反率 |
| `g1_projection_rate`, `g1_degenerate_team_gradient_rate` | 射影の発動率・小ノルム保留率 |
| `g1_team_gradient_norm`, `g1_d0_norm`, `g1_d_star_norm`, `g1_correction_norm` | 勾配と補正のノルム |
| `g1_progress_ratio_before`, `g1_progress_ratio_after` | 内積を`||g_T||^2`で割った値。射影後の目安はκ以上 |
| `g1_team_dot_optimizer_input` | Entropyを加えた後、clip/Adam前の内積 |
| `g1_team_dot_actual_step`, `g1_team_dot_actual_step_min`, `g1_actual_step_negative_rate` | Adam後の実変位との内積・最小値・負になった割合 |

`ACTOR_KL_LIMIT`を別途有効にした場合、上記実更新ログはrollout末尾のKL縮小**前**のミニバッチ更新についての値である。最初のG1比較ではKL上限を使わない。通常のRESUMEではκと小ノルム閾値の変更・脱落を拒否する。G1の理論式・尺度・小ノルム・Adamによる逆転・実環境でのwarmupと再開は`tests/test_team_constraint.py`で検証する。

### 2026年11月12日の初期検証

7体、seed 30/31/32、各条件100 rollout＝4万steps、途中評価8エピソード、独立最終評価32エピソードで5条件を比較した。学習は共通warmup込みで612,000steps、評価は別に1,320,000steps。全条件でEntropy係数0、元の1.6億stepsの学習率スケジュールを維持した。[集計](diagnostics/g1_pilot_20261112/summary.json)、[学習曲線](diagnostics/g1_pilot_20261112/learning_curves.png)、[検証記録](diagnostics/g1_pilot_20261112/verification/checks.json)。

| κ | 射影発動率 | 射影後の制約違反率（FP32許容誤差を超えたもの） | Adam後の内積が負になる割合 |
|---|---:|---:|---:|
| 0 | 4.50% | 0% | 8.29% |
| 0.5 | 100% | 0% | 0.83% |
| 1.0 | 100% | 0% | 0.46% |

各κにつき3seed×100 rollout×8ミニバッチ更新＝2,400更新を集計した。小ノルムによる射影保留は0件。**射影の計算は意図どおりだが、Adamの実更新では制約方向を保てない場合がある。** 4万stepsの独立評価はゼロ報酬エピソードが大半であり、高Team rewardの獲得・公平性改善の有効性は未確認。現時点の結果を性能優位の根拠にはしない。

## 実行

既存のSocialJax用Python環境を使い、リポジトリの `SocialJax/` ディレクトリから実行する。

```bash
conda activate SocialJax
python algorithms/FCGrad/fcgrad_cnn_cleanup.py
```

既定ではGPUが必要。GPUが見えない場合は、1.6億ステップをCPUで意図せず実行せずにエラーで停止する。出力先は `algorithms/FCGrad/runs/cleanup/`。実行済みの出力先は、再開を指定しない限り上書きしない。

### MAE → FCGrad（二段階目）

既存のMAE checkpointから**共有Actorの重みだけ**を読み込む。以下のパスを実際のファイルに置き換え、`SocialJax/` から実行する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_finetune \
  INIT_ACTOR_PATH=/path/to/mae_actor.pkl \
  INIT_ACTOR_CONFIG=/path/to/mae_training_config.yaml \
  PHASE1_ENV_STEPS=160000000 \
  TOTAL_TIMESTEPS=160000000
```

- `INIT_ACTOR_PATH`：MACA/MAE・MHMAE・MAPPOが保存する、seed軸のない共有Actorのparams pickle。FCGradの`*_actor.pkl`や完全checkpointも読み込める。個別ActorのIPPO checkpointは対象外。初回起動で指定し忘れた場合は、ランダム方策で代わりに学習せずエラーにする。
- `INIT_ACTOR_CONFIG`：そのcheckpointを生成した実際の学習設定。活性化関数と環境条件を照合する。省略時はActorと同じディレクトリの`config.yaml`、完全checkpointなら埋め込み設定を使う。いずれもない場合、キー・形状・dtype・有限値だけを検証し、`source_config_verified=false`と記録する。重みだけから体数・初期位置・活性化関数は判定できないため、この場合は実行者が一致を確認する。
- `PHASE1_ENV_STEPS`：選択したMAE checkpointまでの環境ステップ数。例の1.6億は仮の指定であり、途中checkpointならその時点の値にする。省略すると不明扱いとし、総ステップ数も`null`にする。
- `TOTAL_TIMESTEPS`：**Phase 2だけ**の学習予算。Criticのウォームアップを含む。例はPhase 1＋2で3.2億となり、1.6億の一段階実験と同一総予算の比較にはならない。

ActorのAdam状態・学習率スケジュールを初期化し、個人Value＋集団平均Valueの集中Criticは新規に学習する。**最初の10 rolloutはActorとそのOptimizerを固定**する。現設定（8環境×50ステップ）では4,000環境ステップに相当し、11 rollout目からFCGradでActorを更新する。MAEのQ CriticやOptimizerは引き継がない。β=0.7、Guardなし。Actorの初期学習率は現在の一段階設定と同じ`LR=0.001`で、`LR=...`により変更できる。Criticは`CRITIC_LR=0.0005`。

開始時に読み込んだMAEをvalidation 32エピソード・test 64エピソードで評価する。途中validationと最終testの維持率は、それぞれ同じseed・同じエピソード数の開始時評価を基準にする。`evaluations.jsonl`に`baseline_team_return`、`team_return_retention`、`team_return_change`、`phase2_env_steps`、`total_training_env_steps`を記録する。基準報酬が0以下なら維持率は`null`。test評価をcheckpoint選択には使わない。

10 rollout終了時にもvalidationを実施し、`warmup.pkl` / `warmup_actor.pkl`を保存する。初期Value予測・割引リターン実測・判定一致率を、Actor更新前後で比較できる。`metadata.json`にActorのパス・SHA-256・検証済み元設定・ウォームアップ量を記録し、開始時評価の基準値と一緒に完全checkpointにも保存する。

Phase 2の再開では、**元のActorファイルがなくても**完全checkpointから復元できる。同じ学習条件を指定する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  --config-name fcgrad_cnn_cleanup_finetune \
  RESUME=./algorithms/FCGrad/runs/cleanup_7agents_finetune_seed30/latest.pkl
```

`TOTAL_TIMESTEPS`や`LR`などを変更して開始した場合は、再開時にもその値を指定する。評価seed・エピソード数も開始時評価との整合性のため同じ値を使う。`RESUME`時は`INIT_ACTOR_PATH`を読み直さず、Actor・Critic・Optimizer・乱数・環境状態・開始時評価の基準値を復元する。

### 4体・固定配置の論文条件用設定

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py --config-name fcgrad_cnn_cleanup_paper
```

`fixed_spawn_positions` は、標準のSocialJaxにはない環境側の追加設定。別のチェックアウトへFCGradフォルダだけをコピーした場合は、`SocialJax/` から同梱パッチを一度適用する。

```bash
git apply --check algorithms/FCGrad/patches/cleanup_paper_options.patch
git apply algorithms/FCGrad/patches/cleanup_paper_options.patch
```

既に環境が `fixed_spawn_positions` に対応している場合はパッチ適用不要。`Clean_up.__init__()` のunexpected keywordエラーは、YAMLと環境実装が揃っていないことを示す。このFCGrad設定では `shared_reward_reduction` の指定は不要で、環境の標準の合計報酬を返させ、学習側で個人報酬から集団平均を計算する。

環境・ネットワーク初期化に成功してから `config.yaml` を保存する。旧版の初期化失敗で `config.yaml` と `hydra/` だけが残った出力先は、そのまま再試行できる。学習結果やcheckpointのある出力先の上書きは禁止する。

## 採用した仕様

- Actorは全エージェントで共有。構造・パラメータ名は現在のMAE/MAPPO Actorに合わせる。ActorへのID入力の追加や既存Actorの変更はしない。
- 集中Criticは個人Value 7 headと集団**平均**Value 1 head。Actorとはパラメータを分離する。
- 元の個人報酬は `shared_rewards=true` の環境の `info["original_rewards"]` から取得する。集団目的にはその平均を使う。
- 初期状態分布から独立したseedで32状態を用意する。個人Valueの状態平均と、そのエージェント平均を分岐に使い、rollout内のPPO更新中は固定する。これは原論文で実装方法まで確認できた仕様ではなく、今回の設計選択。
- γ=0.99、GAE λ=0.95。Advantageはrollout全体の全エージェント・両目的から求めた共通標準偏差で割り、平均は差し引かない。Criticターゲットと分岐の目的値は元の単位を保つ。
- 各PPOミニバッチで、同じActorパラメータからエージェントごとの個人／集団勾配を計算する。**各ペアにFCGradを適用してから等重みで平均**し、エントロピー勾配を一度加え、global-norm clippingとAdamを一度適用する。
- 全Actorパラメータをまとめた内積・ノルムを使う。ミニバッチは時刻・並列環境の組を抽出し、各組の全エージェントを揃える。PPOの各ミニバッチ更新はscanのcarryを使い、更新を累積する。
- 最初の10 rollout（現設定では4,000環境ステップ）はCriticのみを更新する。Actor・そのOptimizer状態は固定する。この初期化期間も総学習ステップに含める。
- 現在の7体設定は8環境×50ステップ、4ミニバッチ×2 epoch、Actorの初期学習率1e-3、Criticは5e-4。PPO clip幅は0.2/7とする。実行時の実値は各runの`config.yaml`に保存する。

原論文の4体・IPPO・非対称な初期位置と完全に同じ実験ではない。性能差を体数だけの効果に帰属させない。1 seedの結果から学習seed間の再現性を結論しない。

## 評価と出力

初期方策、約500万学習ステップ間隔、最終方策を評価する。途中評価は固定した独立seedで32エピソード、最終評価は別のseedで64エピソード。評価中はActorを固定する。学習は最後のcheckpointを採用し、途中評価で最良モデルを選ばない。

- `config.yaml`, `metadata.json`: 全設定と実行環境。
- `training.jsonl`: 勾配衝突率、個人／集団優先率、勾配ノルム、集約後の集団勾配との内積、目的値、完走時の報酬等。
- `evaluations.jsonl`: Team return、Gini/Jain、最小個人報酬、ゼロ報酬割合、エージェント別報酬・清掃行動回数。
- `validation_step*.npz`, `test_step*.npz`: 各エピソードの元の個人報酬、割引リターン、清掃行動、初期Value予測を保存。
- `initial.pkl`, `warmup.pkl`, `latest.pkl`, `final.pkl`: Actor/Critic・Optimizer・環境・乱数・途中のエピソード集計を含む再開用checkpoint。新規runでは開始時評価の基準値と、二段階目の初期化情報も保存する。
- `*_actor.pkl`: 既存の評価形式に合わせたActorパラメータ単体。

Gini/Jainは**エピソードごとに計算してから平均**する。全員0報酬のエピソードでは未定義（NPZはNaN、JSONはnull）とし、`gini_positive_episodes` / `jain_positive_episodes` はチーム報酬が正のエピソードに条件付けた平均と明示する。全員0報酬の割合も必ず併記する。

学習用の割引リターンと、評価用の非割引累積報酬を区別する。完走評価ではCriticと実測の割引リターンの誤差・低報酬判定の一致率も記録する。評価の環境ステップは1.6億学習ステップに含めず、別途カウントする。

### 学習済みモデルの挙動をGIFで確認する

`SocialJax/` から、保存先の `final.pkl`（途中なら `latest.pkl`）を指定する。

```bash
python algorithms/visualize_rollout.py --env clean_up \
  --ckpt algorithms/FCGrad/runs/cleanup/final.pkl \
  --steps 1000 --seed 3 --gif
```

再開用checkpointからActorだけを抽出し、保存された `ENV_KWARGS` と `ACTIVATION` を使う。4体・固定配置の学習では、その体数と配置も引き継ぐ。出力は既定で `evaluation/rollouts/clean_up/final/rollout.gif`。複数の学習結果を保存する場合は `--out` で出力先を分ける。

`final_actor.pkl` も指定でき、同じディレクトリに `config.yaml` があれば自動で読む。Actorファイルだけを移動した場合は `--config /path/to/run/config.yaml` を追加する。`--num-agents`、`--num-inner-steps`、`--activation` を明示すると、その項目は保存設定より優先される。通常は学習時と同じ設定を使う。

既定では評価と同じく方策から行動をサンプリングする。最大確率の行動を観察したい場合は `--greedy`、各フレームも保存したい場合は `--frames` を追加する。

**環境の既存仕様について：** 現在のClean Upはリセット遷移で返却する共有報酬を0にする一方、`original_rewards` に最後のリンゴ取得イベントを残す場合がある。この実装は合意した `original_rewards` を一貫して使用し、環境自体は変更しない。返却された共有報酬との差を `environment_reward_discrepancy_count` と評価時の `environment_team_return` で記録する。他の実装のログと比べるときは報酬の取得元を揃える。

## 動作確認

### Phase 2の急落を調べる短い比較実験

`diagnose_finetune.py`は保存済み`warmup.pkl`から学習状態を複製し、同じ環境状態・乱数・Actor/Critic・Optimizer状態から比較する。元runは変更せず、新しい出力先だけに結果を保存する。**元の`TOTAL_TIMESTEPS`と学習率スケジュールを保持**したまま、指定した更新回数で停止する。

```bash
python algorithms/FCGrad/diagnose_finetune.py \
  --checkpoint algorithms/FCGrad/runs/cleanup_7agents_finetune3_seed30/warmup.pkl \
  --output algorithms/FCGrad/diagnostics/my_ablation \
  --updates 500 --eval-every 100 --episodes 8 \
  --variants fcgrad collective no_entropy centered
```

現設定では500更新＝20万環境ステップの追加学習。`collective`は射影も個人目的の混合も使わない集団目的のみの対照、`weighted`は射影なしの重み付き混合、`no_entropy`はEntropy係数0、`centered`は個人Value各headと集団Value headそれぞれのrollout内平均をAdvantageから引き、引き続き全目的共通の標準偏差で割る。`col_centered`と`unclipped_value`も指定できる。`BETA=1`を集団目的のみの対照として扱わない。

`--variants guarded --guard-retention 0.9 --eval-every 50`では、FCGradの更新自体を変えず、50更新ごとの評価で開始時Team returnの90%を下回ったブロックのActor/Criticと両Optimizerを、最後に受理された状態へ戻す。環境と乱数は巻き戻さない。これは**診断用の評価付きGuard**で、有限サンプルの判定であり、評価間の性能維持や未知seedでの維持を保証しない。候補方策の報酬・公平性、受理/棄却、復元後の報酬・公平性を分けて記録する。`--confirmation-episodes 32`を付けると、判定に使わない別seed（既定900030）でも開始時/最終方策を評価する。

診断用Guardのcheckpointは可視化・評価に使える。通常の`RESUME`はGuardの脱落を防ぐため拒否する。継続には診断スクリプトの`--guard --resume-guarded`を使い、元と同じ`--eval-every`・`--episodes`・`--eval-seed`・`--guard-retention`を指定する。基準報酬、元checkpoint、受理/棄却回数、最後の受理stepを保持し、判定基準や混合係数の変更は拒否する。`--updates`は追加するrollout数で、ログの`branch_env_steps`は元warmupからの累積値となる。

`FCGRAD_MIX`（既定1.0）は、各エージェントへのFCGrad適用と集約を終えた方向を、集団勾配の平均と混ぜる係数λである。`(1-λ) mean(g_col) + λ d_FCGrad`をEntropy・Adamの前に適用する。λ=1は従来のFCGrad、λ=0は集団目的のみと同じ方向となる。`BETA`とは別の係数であり、衝突時の分岐にも混合が適用される。

```bash
python algorithms/FCGrad/diagnose_finetune.py \
  --checkpoint algorithms/FCGrad/runs/cleanup_7agents_finetune3_seed30/warmup.pkl \
  --output algorithms/FCGrad/diagnostics/my_mixture \
  --updates 500 --eval-every 50 --episodes 8 --guard \
  --variants mix_01 mix_03 --confirmation-episodes 32 --confirmation-seed 900130
```

`--guard`はどの比較方式にも評価付きGuardを適用する。λ=0.1/0.3の短期比較→有望条件と従来Guardの長期比較→条件が残ればPhase 2 seed反復という手順と判定条件を[実験手順](diagnostics/mixture_protocol_20261109.md)に記録した。

### 方策KLによる汎用的な更新幅制御

`ACTOR_KL_LIMIT`（既定`null`）は、1 rolloutの全ミニバッチ更新後のActor候補を、更新前Actorとの平均KLが上限内になるよう縮小する。KLは当該rolloutの全状態・全agentで計算し、Entropy・Adam適用後の最終パラメータ差分へ同じスカラーを掛ける。縮小探索はFP32誤差を考慮し上限の98%を目標とする。再測定で上限を超えた場合はActorパラメータを更新前の値にし、数値上のフォールバックを記録する。

Critic、ActorのAdam moment・step、環境・RNGは進めたままとする。これは評価報酬を使わない制御であり、特定行動の意味・行動IDも使わない。観測状態における平均KLの上限で、元MAEからの累積KLやTeam returnを保証しない。通常RESUMEでも上限の変更・脱落を拒否する。

`actor_kl_proposed`、`actor_kl_applied`、`actor_update_fraction`、`actor_kl_limited`をrolloutごとに記録する。`actor_kl_numeric_fallback`は制限付き更新での数値上のフォールバックを表す。既存のミニバッチ診断は縮小前の内部更新についての値なので、最終的に適用した変化量はこれらのrollout単位の値で確認する。上限なしでも`UPDATE_DIAGNOSTICS=true`ならrollout単位のKLを記録する。

```bash
python algorithms/FCGrad/run_policy_step_study.py \
  --checkpoint algorithms/FCGrad/runs/cleanup_7agents_finetune3_seed30/warmup.pkl \
  --output algorithms/FCGrad/diagnostics/my_policy_step_study
```

FCGrad / 集団目的のみ × KL上限なし / 1e-5 / 1e-6の6条件を各20万steps実行し、別32エピソードで維持率90%以上のFCGrad候補を選ぶ。候補があれば同じ上限の集団目的とともに各100万stepsまで継続し、最後に選択に使わない64エピソードで共通評価する。Guardは使わない。[事前の検証手順と解釈上の条件](diagnostics/policy_step_protocol_20261110.md)。

2026年11月10日の実行では、上限1e-6を100万stepsまで継続し、別64エピソードで元MAEはTeam return 2789.6 / Jain 0.7204、FCGradは2689.0 / 0.7457（維持率96.39%）、集団目的のみは2777.4 / 0.7181となった。更新幅制御には予備的な改善が見られたが、1e-6の実測平均KL比は0.6384と揃わず、方向だけの比較は未完了。1回のKL制限は元方策からの累積乖離を制限しないため、100万stepsより長期の持続性は未確認である。[報告](diagnostics/policy_step_20261110/report/report.md)・[図](diagnostics/policy_step_20261110/report/comparison.png)・[元データと統計](diagnostics/policy_step_20261110/report/summary.json)。特定シナリオの行動に特化した介入は使っていない。

### KL上限1e-6を1.6億stepsまで継続し、wandbで見る

```bash
# SocialJax/から、GPUとwandb認証が利用できる環境で起動
python algorithms/FCGrad/launch_kl_long.py

# 中断後に、最新checkpointと同じwandb runへ再開
python algorithms/FCGrad/launch_kl_long.py --resume
```

`config/fcgrad_cnn_cleanup_kl_long.yaml`を使い、100万Actor学習stepsの試験の完全checkpointから継続する。`TOTAL_TIMESTEPS=160000000`は**warmup400万stepsを含むPhase 2総量**で、開始時点500万stepsから残り1.55億stepsを学習する。Actor/Critic・両Optimizer・環境・RNG・元MAE評価基準・学習率減衰を維持する。KL測定と縮小探索の処理も短期試験から変更しない。Guardは使わない。

wandbの主な指標は`validation/team_return`、`validation/team_return_retention`、`validation/jain_positive_episodes`、`validation/gini_positive_episodes`、`train/actor_kl_applied`、`train/actor_update_fraction`。既定の横軸`env_step`はPhase 2総stepsで、`actor_env_step`にはwarmup後のstepsも記録する。学習・評価・最終テストが同じ環境stepでも欠落しないよう、wandb内部の履歴indexと環境stepを分けて送信する。

100万stepsごとに固定32エピソードで評価・`latest.pkl`を保存し、500万stepsごとに`step*.pkl`も残す。最後に元の設定と同じ64エピソードで評価する。`wandb_run.json`にrun ID・URL、`launch.json`に起動PID・コマンド・出発checkpoint、`console.log`に標準出力、`resumed.pkl`に再開直後の状態を保存する。`WANDB_NAME`で表示名、`WANDB_ID`で明示的な再接続先も指定できる。同じ出力先からの再開は保存済みrun IDへ接続する。

2026年11月10日に[長期run](https://wandb.ai/j-jiseong-okayama-university/socialjax_clean_up/runs/uoil79yh)を起動し、サーバーへの指標の到着を確認した。その後、急落を受けてユーザーの依頼により3140万stepsで停止した。最後の評価は3100万stepsでTeam return 1003.84 / Jain 0.95046。checkpointとログは保存し、自動再開は行わない。[実行条件・停止記録と再開方法](diagnostics/kl_long_run_20261110.md)。

通常の学習でも、`ACTOR_OBJECTIVE=collective`、`ADVANTAGE_CENTER=per_head`、`UPDATE_DIAGNOSTICS=true`を指定できる。既定値は従来の`fcgrad`・`none`・`false`で、基本アルゴリズムは変更しない。異なる更新方式への切替えは`RESUME`では拒否し、この診断スクリプトによる明示的な分岐を使う。

診断時は、rollout方策からのKL、clip率、Entropy勾配の大きさ、FCGrad候補方向と集団勾配の内積、**AdamとEntropy適用後の実際のパラメータ変化**と集団勾配の内積、PPO代理目的の変化、各headのAdvantage平均/標準偏差/正値割合、終端サンプル割合を記録する。`mean_collective_dot_direction`は従来のFCGrad候補についての値で、対照方式が実際に要求した方向は`collective_dot_requested_direction`で確認する。

`confirm_diagnostics.py --baseline /path/to/warmup.pkl --experiments /path/to/ablation_dir --output /path/to/new_confirmation_dir --episodes 32 --seed 900030`で、保存済みの各条件の`final.pkl`を同じ独立評価条件で再評価できる。エピソード別NPZ、比較JSON、開始時観測における元MAEからの方策KLを保存する。

2026年11月9日の実行では、同じ10000-rolloutウォームアップcheckpointから各20万ステップを比較した。独立seed・32エピソードで、元MAEはTeam return 2783.3 / Jain 0.719、FCGradは854.5 / 0.904、集団目的のみは2653.9 / 0.733、射影なし混合は1078.8 / 0.902。Entropy係数0とAdvantage中心化でも急落は解消しなかった。

90%下限の評価付きGuardは2626.1 / 0.771（報酬維持率94.4%）だったが、10判定中2回受理・8回棄却で、4万追加ステップ時点の改善点をその後保持した結果である。継続的な公平性改善は未確認。いずれも1学習seedの短期試験であり、長期性能・統計的優位性の結論には用いない。

続けてλ=0.1/0.3＋Guardの20万steps比較と、選択したλ=0.3・従来Guardの各100万steps比較を実行した。新しいseed900230・64エピソードでは、元MAEは2777.4 / Jain 0.7179、λ=0.3は2531.6 / 0.7964（維持率91.15%）、従来Guardは2453.1 / 0.7984（88.32%）。λ=0.3は50判定中5回受理・最後26万steps、従来Guardは3回・最後32万stepsで、後半は両方とも停滞した。事前に定めた公平性の改善条件に達せず、500万stepsへの延長と複数seed反復は実施しなかった。[詳細報告](diagnostics/mixture_report_20261109/report.md)・[比較図](diagnostics/mixture_report_20261109/comparison.png)・[集計データ](diagnostics/mixture_report_20261109/summary.json)。

同じ方策とPRNG keyでもGPU評価が完全には再現しないことを確認した。Guard継続時の元方策の再評価は観測値として保存し、元の受理履歴と基準報酬を引き継ぐ。新しい更新候補の下限は変更しない。固定8エピソードの判定通過が未知評価での90%維持を保証しない点も実測された。

`prepare_finetune_warmup.py --actor-checkpoint /path/to/original/warmup.pkl --output /path/to/new_seeds --seeds 31 32`は、同じMAE Actorのパラメータだけを読み、各Phase 2 seedのCritic・Optimizer・環境・RNGを新規初期化してwarmupまで学習する。元のTOTAL_TIMESTEPSと学習率スケジュールを維持する。これは固定MAE Actorを条件とする反復の準備用で、独立なMAE事前学習seedの反復にはならない。CPU短縮実環境で確認したが、今回の本格seed反復には使っていない。

- [比較データ（独立評価）](diagnostics/finetune_confirmation_20261109/comparison.json)
- [更新方向・KL・終端Advantageなどの統計](diagnostics/finetune_investigation_20261109.json)
- [学習曲線と効率性–公平性の比較図](diagnostics/finetune_investigation_20261109.png)

### テスト

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s algorithms/FCGrad/tests -v
```

実環境での短い機能確認（この短さでは性能を評価できない）：

```bash
JAX_PLATFORMS=cpu python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  REQUIRE_GPU=false TOTAL_TIMESTEPS=64 NUM_ENVS=2 NUM_STEPS=8 \
  NUM_MINIBATCHES=2 UPDATE_EPOCHS=2 CRITIC_WARMUP_UPDATES=1 \
  INITIAL_STATE_COUNT=4 EVAL_EPISODES=2 TEST_EPISODES=2 \
  ENV_KWARGS.num_inner_steps=16 LOG_INTERVAL_UPDATES=1 \
  EVAL_INTERVAL_STEPS=32 CHECKPOINT_INTERVAL_STEPS=32 \
  OUTPUT_DIR=./algorithms/FCGrad/runs/smoke
```

## 再開

同じ学習設定で再開する。学習率スケジュールと乱数・Optimizer状態も復元する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup.py \
  RESUME=./algorithms/FCGrad/runs/cleanup/latest.pkl
```

wandbに送信する場合は`WANDB_MODE=online`、ローカル出力だけを使う場合は`WANDB_MODE=disabled`を指定する。長期用設定は`online`。JSONLとNPZだけでも評価できる。

## 検証状況（2026年11月10日）

CPUで**34テストが成功**。既存の勾配調整・GAE・公平性・可視化互換性の検証に加え、元のMAE/MHMAE Actor定義との方策出力の一致、Actorだけの引き継ぎ、形状・設定の不一致の拒否、10 rollout中のActor/Optimizer固定、11 rollout目のActor更新、ウォームアップ途中の再開の完全一致、集団目的のみの対照、診断値の有限性、GuardのActor/Critic/Optimizer復元と通常RESUMEによるGuard脱落の防止、混合係数の両端と中間値、Guard継続時の基準・カウンタ保持と条件変更の拒否、固定Actorを引き継ぐ新しいPhase 2 seedでのCritic・Optimizer・乱数の初期化、KLによるスカラー縮小と制限内候補の保持、Critic・Optimizer moment・RNGの維持、通常RESUMEでのKL上限の変更拒否を確認した。wandbについては同じ環境stepでの学習・評価・最終テストの記録、run IDの再利用、再開時評価、モデルsnapshot保存も確認した。

二段階目の起動処理を7体の実環境で192学習ステップ・16ステップの短縮エピソードで実行し、開始時評価・ウォームアップ終了時評価・最終評価・保存を確認した。元のActor/設定ファイルを削除して完全checkpointから再開し、中断なしの場合と同じ最終状態になること、評価基準と総学習量も復元されることを確認した。専用YAMLのHydra設定合成も確認済み。

以前のCLI機能確認では1000ステップ完走評価も実施済み。学習済みMAE checkpointを使うGPUでの急落調査とGuardの短期比較は上記に記載する。本格学習runの観測結果と研究上の解釈は研究メモにも記録する。

## 時間で清掃担当を交代するルール方策による実現可能性の確認

`role_rotation.py` は全体マップ・時計・個体IDを使い、清掃と収穫の担当を一定時間ごとに交代させる。学習・報酬変更・環境変更は行わない。`evaluate_role_rotation.py` が元MAE、同じ移動処理の固定役割、交代役割を比較し、開発評価と独立した最終評価を保存する。

2026年11月11日の7体・1,000ステップ、独立64エピソードでは、元MAEはTeam return **2794.6 / Jain 0.7159**、清掃2体固定は **3192.0 / 0.6994**、約143ステップごとに担当を交代する方策は **3082.9 / 0.9970**。交代方策は元MAEの110.3%、固定役割の96.6%の報酬を保ち、全64エピソードでJainが0.95以上となった。公平性はエピソード内で計算してから平均した。

これは非割引累積外的報酬についての具体例である。gamma=0.99の割引チーム報酬は元MAEの85.1%となった。全体マップ・時計・個体IDを利用するため、現在の局所観測のみ・記憶なしのActorでの表現可能性や学習可能性は示していない。

- [報告と再実行コマンド](diagnostics/role_rotation_20261111/report.md)
- [比較図](diagnostics/role_rotation_20261111/comparison.png)・[担当交代のGIF](diagnostics/role_rotation_20261111/rotating_roles.gif)
- [最終統計](diagnostics/role_rotation_20261111/test.json)・[実行条件](diagnostics/role_rotation_20261111/manifest.json)

追加の3テストで、担当時間の均等性、除去可能な汚れの判定とinventory非依存、既存MAE評価との報酬・乱数列の一致を確認した。GIFの再生時にも最終評価との行動・報酬・位置の完全一致を確認した。

## 観測修正と短時間の模倣学習（2026-11-11）

Cleanupの自己・他者・inventoryの添字ずれを修正し、累積取得数をint32へ変更した。新しい既定値は`observation_version=corrected`。過去のモデル・評価の再現には`legacy`を使う。新しいCleanup YAMLとFCGrad checkpointに版を記録し、旧モデルの暗黙の観測変更を再開・転移時に拒否する。過去の停止済み長期run用YAMLはlegacyを維持し、当該runは再開していない。

`imitate_role_rotation.py`で、修正済み局所観測の小さいCNN/MLPと、同じ構造に時刻・IDを加えた条件を比較した。教師4エピソード（28,000組）で1,000更新後、自律実行4エピソードへの教師ラベルを追加し、さらに1,000更新した。両条件の学習と独立16エピソードの評価はCPUで約180秒。

教師状態での行動一致率は67.5% / 70.0%となったが、自律実行時の平均チーム報酬は3.81 / 0.0で、教師の3099.25を再現できなかった。ゼロ報酬を公平と見なさない。この短時間の失敗は、観測制約だけによる不可能性を証明せず、学習量・容量・教師との情報差・誤りの蓄積が残る。

- [模倣学習の報告・再実行方法](diagnostics/imitation_20261111/report.md)
- [評価統計](diagnostics/imitation_20261111/test.json)・[教師データ上の入力重複](diagnostics/imitation_20261111/observation_aliases.json)
- [環境修正による遷移の不変性と旧観測の再現](diagnostics/imitation_20261111/environment_verification.json)

## 現在状態の価値による保護判定の予備検証（2026-11-17）

[追加プログラム](fcgrad_cnn_cleanup_state_priority.py) と [専用設定](config/fcgrad_cnn_cleanup_state_priority.yaml) を使用する。既存の `fcgrad_cnn_cleanup.py`・`core.py`・既存YAMLは変更していない。SocialJaxディレクトリから、通常のGPU用環境で実行する：

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup_state_priority.py SEED=40
```

収集時の各 `(時刻, 環境, エージェント)` における個人価値を、その時刻・環境の全員の個人価値平均と比較する。集団Criticのheadとの比較ではない。判定は収集時の予測で固定し、PPO epoch内でCriticが更新されても変えない。

各エージェントのサンプルを低価値側・高価値側の2群に分け、群ごとの個人・集団PPO勾配を計算してFCGradで調整する。再集約は群のサンプル数／ミニバッチサンプル数を重みとし、最後にエージェント間で平均する。Advantage正規化は群分け前の従来のミニバッチ単位を維持する。空の群は寄与ゼロ、非空の少数群はそのまま使い、件数を診断ログに残す。サンプル1個ずつへの射影は行わない。

- `BETA=0.85`、低価値側 `lambda=0.5`、高価値側 `lambda=1`。全体MIXは1、G1・目的切り替え・累積報酬による保護条件は追加しない。
- 個人・集団Criticは最初から独立に初期化・学習する。古い0.4Mの共有ウォームアップcheckpointは自動継承しない。
- ウォームアップは **1000 rollout更新＝0.4M環境steps**。この間ActorとActor optimizerは更新しない。総160Mに含むため、Actor学習は残り159.6M環境stepsで行う。
- 判定の違いだけを見る対照は、同じ追加プログラム・同じseedで以下を実行する。こちらは固定初期状態の判定を使い、1000更新のウォームアップと初期化方式は一致する。出力先とW&B名には判定モード・ウォームアップ長・seedを含め、両条件を区別する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup_state_priority.py SEED=40 FCGRAD_PRIORITY_MODE=initial
```

状態判定のログには `priority_rollout_low_fraction`、旧判定との一致率 `priority_initial_state_agreement`、`priority_empty_group_fraction`、群の最小件数 `priority_min_active_group_count` などを追加する。分岐発動率は群のサンプル比率で重み付けした値であり、サンプルごとの勾配衝突率ではない。

再開は同じ判定モード・設定で `RESUME=.../latest.pkl` を指定する。判定モードの暗黙の切り替えは拒否する。CPUの9テストで、条件付き勾配の復元・サンプル数重み・空群、初期状態判定対照と既存コードの更新一致、両CriticのウォームアップとActor凍結、完全再開、固定初期状態集合に依存しない状態判定、CLIの評価・保存を確認した。長時間GPU学習は起動しておらず、性能は未検証である。

## 獲得済み報酬と割引価値による3群の簡易検証（2026-11-17）

同じ追加プログラムで [累積報酬用設定](config/fcgrad_cnn_cleanup_cumulative_priority.yaml) を選ぶ：

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup_state_priority.py --config-name=fcgrad_cnn_cleanup_cumulative_priority SEED=40
```

専用設定の既定モードは **`FCGRAD_PRIORITY_MODE=cumulative_three_group`**。行動選択直前までの非割引の元の個人報酬和 `C_i(t)` と、収集時の個人Critic予測 `V_ind[i](s_t)` を、それぞれ同じ時刻・環境の全員平均と比較する。両者を足した合計スコアは使わない。

| 群 | 将来価値 | 獲得済み報酬 | 衝突時の処理 |
|---|---|---|---|
| A | 平均以下 | 平均以下 | 低価値側の射影をlambda=0.5で保持し、集団勾配を0.5混合 |
| B | 平均以下 | 平均より高い | lambda=0で集団勾配そのものを使用 |
| C | 平均より高い | 問わない | 従来の高価値側の射影をlambda=1で保持 |

A/Cのlambdaは既存の `FCGRAD_CONFLICT_LAMBDA_LOW/HIGH`、Bは `FCGRAD_CONFLICT_LAMBDA_B` で明示する。等値は平均以下へ分類する。非衝突時は全群で既存のbeta混合を使う。

各群で平均勾配を作ってから調整し、群のサンプル数／ミニバッチサンプル数に比例して再集約する。空群の寄与はゼロとする。以前追加した合計スコアの2群方式は `cumulative_grouped` という別モードとして識別し、この専用設定では選ばない。保存名が異なるため、過去の2群runと3群runを混同しない。

現在の `GAMMA=0.99` をActor用GAE・両Critic学習とも維持する。追加Critic・報酬変更・割引率変更・時間による倍率は導入しない。過去と将来の平均比較を別々に行うため、両者の割引期間の違いを倍率で補正する操作も入れない。

`C_i(t)` はrolloutをまたいで持ち越し、終端報酬を記録した後にエピソード境界でゼロへ戻す。当該行動の報酬や完了後のリターンを、その行動直前の判定へ混入させない。スコア判定は収集済みデータから行い、PPO epoch内で変えない。Runnerの既存の環境別累積報酬を利用するため、checkpoint再開でも途中エピソードの獲得済み報酬を維持する。

比較対象は前節の `state_grouped`。ウォームアップ1000更新＝0.4M steps、総160M steps、独立Criticの初期化、`BETA=0.85`、A側 `lambda=0.5`・C側 `lambda=1` などを揃える。将来価値が平均以下のサンプルを獲得済み報酬でA/Bへ分け、Bだけlambda=0にする案を検証する。ただし射影は群ごとの平均勾配に適用するので、群分割自体の影響も含み、個々のBサンプルだけを事後置換する操作と同一ではない。出力先・W&B名はモード名で分かれる。元の `fcgrad_cnn_cleanup.py` と `state_grouped` の既定設定は維持する。

各群のサンプル比率 `priority_group_a/b/c_sample_fraction` と、サンプル数で重み付けした群の衝突率 `priority_group_a/b/c_conflict_rate` を記録する。B群が実際に現れ、集団勾配への置換がどの程度発動したかを確認できる。個人別の過去報酬・将来価値の平均と、格差の大きさ `priority_past_gap_abs_mean`・`priority_future_gap_abs_mean` も記録する。各エピソードのJain/Gini・最低個人報酬とTeam returnは従来どおり独立評価する。

CPUの計14テストが通過した。3群の境界・等値条件、A/B/Cそれぞれの衝突時の方向とBの非衝突時混合、空群、当該行動報酬の除外、rolloutをまたぐ持ち越し、終端でのリセット、途中エピソードからの完全再開、CLI・メタデータ保存を確認した。長時間GPU学習は起動していない。

## 過去報酬で保護強度を選ぶ4群検証（2026-11-18）

[4群用設定](config/fcgrad_cnn_cleanup_cumulative_four_priority.yaml) は `FCGRAD_PRIORITY_MODE=cumulative_four_group` を選ぶ。過去報酬は行動直前までの元の個人報酬和、将来価値は収集時の割引個人価値であり、それぞれ同じ時刻・環境の全エージェント平均と比較する。平均と等しい場合は「低い側」へ入れる。個人価値の比較相手は、従来どおり個人価値の全員平均である。

| 群（過去・将来） | 衝突時の射影 | 保持率 | 使用方向 |
|---|---|---:|---|
| LL：過去が平均以下・将来も平均以下 | 個人勾配を集団勾配に直交化したpL | 1 | pL |
| LH：過去が平均以下・将来は平均より高い | 集団勾配を個人勾配に直交化したpH | 1 | pH |
| HL：過去が平均より高い・将来は平均以下 | pL | 0.5 | 0.5*pL + 0.5*g_col |
| HH：過去が平均より高い・将来も平均より高い | pH | 0.5 | 0.5*pH + 0.5*g_col |

過去が低い場合の係数を `FCGRAD_CONFLICT_LAMBDA_PAST_LOW=1.0`、高い場合を `FCGRAD_CONFLICT_LAMBDA_PAST_HIGH=0.5` として明示する。このモードでは従来の `FCGRAD_CONFLICT_LAMBDA_LOW/HIGH` は保持率に使用しない。将来の高低で射影の種類、過去の高低で射影の保持率を選ぶ設計である。非衝突時は全群で従来のbeta混合を維持する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup_state_priority.py --config-name=fcgrad_cnn_cleanup_cumulative_four_priority SEED=40
```

サンプルを4群に分類し、各群の平均勾配に調整を適用した後、群のサンプル数に比例して再集約する。Advantageは群分け前に正規化し、空群の寄与はゼロ。学習基盤は独立Critic、`GAMMA=0.99`、`BETA=0.85`、ウォームアップ1000更新＝0.4M環境steps、総160M環境steps（ウォームアップ込み）を維持する。判定は収集時の値で固定し、過去報酬をrollout境界で切らず、エピソード終了後にリセットする。

出力先・W&B名に `cumulative_four_group` を含め、既存の2群・3群runと区別する。各群のサンプル比率 `priority_group_ll/lh/hl/hh_sample_fraction` と衝突率 `priority_group_ll/lh/hl/hh_conflict_rate` を記録する。既定係数では、低価値側の緩和率はHLの衝突率、高価値側の緩和率はHHの衝突率に一致する。モードと過去報酬別の係数をcheckpointの整合性チェックに含め、暗黙の条件変更による再開を拒否する。

CPUの計18テストが通過した。4群の分類と等値条件、各群の射影・混合、非衝突時のbeta混合、空群と件数による重み、4群勾配から元のPPO勾配の復元、CLI・メタデータ保存、累積報酬の持ち越し・終端リセット・完全再開、既存モードの動作を確認した。長時間GPU学習は起動していない。

## 4群ごとに保護を選ぶ追加検証（2026-11-18）

[追加設定](config/fcgrad_cnn_cleanup_cumulative_four_selective.yaml) は、上記と同じ4群の分け方で、勾配衝突時の保持率を **LL=0.5、LH=1、HL=0、HH=0** とする。

| 群（過去・将来） | 衝突時の使用方向 |
|---|---|
| LL：過去が平均以下・将来も平均以下 | 0.5*pL + 0.5*g_col |
| LH：過去が平均以下・将来は平均より高い | pH |
| HL：過去が平均より高い・将来は平均以下 | g_col |
| HH：過去が平均より高い・将来も平均より高い | g_col |

SocialJaxディレクトリから実行する。seedを変える場合は `SEED=40` を変更する。

```bash
python algorithms/FCGrad/fcgrad_cnn_cleanup_state_priority.py --config-name=fcgrad_cnn_cleanup_cumulative_four_selective SEED=40
```

`FCGRAD_CONFLICT_LAMBDA_LL/LH/HL/HH` で各群の係数を指定する。nullの場合は従来の過去報酬別の係数へ戻るため、前の4群設定の動作は維持される。新設定は4係数をすべて明示し、過去報酬別の係数より優先する。非衝突時は全群で従来のbeta混合を使い、HL/HHも常時集団勾配にするわけではない。

ウォームアップ1000更新、独立Critic、割引率、正規化、群のサンプル数による集約、総学習量は前の4群設定と同じ。新設定の出力先とW&B名には `selective` を加え、前のrunと区別する。実際の4係数をメタデータへ保存し、checkpoint再開時の係数変更を拒否する。群ごとの比率・衝突率を用い、LLの半混合およびHL/HHの集団勾配への置換がどの程度発動したか確認する。この設定で低価値側の緩和率はLLとHLの衝突率の和、高価値側の緩和率はHHの衝突率となる。

CPUの計21テストが通過した。新しい4係数での方向・件数重み・非衝突時の処理、設定継承、CLIでの学習・評価・保存、メタデータと緩和率、再開時の係数チェック、既存モードの回帰を確認した。長時間GPU学習は未実行である。

## 低価値側緩和における共有Actor集約の診断（2026-11-18）

[診断プログラム](diagnose_aggregation.py) で、固定初期状態判定・低価値側lambda=0.5／高価値側lambda=1の最終checkpointを調べた。対象は `cleanup_separate_relax_low_seed30`（W&B `fin4m3eo`）と `cleanup_separate_relax_low_seed40`（`qz5ro53u`）。両方160M終了時のActor・両Criticを固定し、新しいon-policy rolloutを収集した。既存の学習コード・checkpointは変更せず、optimizer更新・追加学習は行っていない。

probe seed 20261118／20261119ごとに64 rollouts、各runで計51,200環境steps・512ミニバッチ・10,752エージェントペアを測定した。収集長50、並列環境8、ミニバッチ4、Advantage正規化、初期状態集合と保護係数は保存設定を使う。各ミニバッチを更新前の固定方策で独立に測るため、過去160Mの全更新やPPO後続epochを再現するものではない。

| 指標 | 学習seed 30 | 学習seed 40 |
|---|---:|---:|
| 調整後勾配同士のペア衝突率 | 50.47% | 49.23% |
| 集団勾配同士のペア衝突率（比較用） | 50.37% | 49.63% |
| 低価値側：個人目的への非負から負への反転率 | 28.39%（540/1902） | 29.92%（569/1902） |
| 集約後の方向と全体の集団勾配が対立するミニバッチ率 | 0.20%（1/512） | 0.78%（4/512） |
| 集約後方向と全体の集団勾配の平均cosine | 0.915 | 0.930 |

ペア衝突は自己ペア・重複・ゼロ勾配を除き、cosine < -1e-6と定義する。個人目的の反転は、個人勾配 `u_i`、調整後寄与 `q_i`、共有方向 `D=mean_i(q_i)` について、`cos(u_i,q_i)>=-1e-6` から `cos(u_i,D)<-1e-6` になった件数を数える。分母は個別調整後に非負だったケースのみ。lambda緩和で最初から負だったケースは別に集計しており、低価値側では両seedとも7.13%だった。

集約で個人目的の局所的な非悪化が失われる例は両学習seedで確認できた。ただし、集団勾配だけでもペア衝突が同程度に発生し、単なるペア衝突率はFCGrad固有の問題や報酬停滞の原因を示さない。また、集約方向はほとんどのミニバッチで全体の集団勾配と同方向の成分を持つ。この段階で「全体の集団勾配との負の内積だけを除く」補正が発動する場面は少ない。個人目的は正規化されたPPO surrogateであり、その符号反転は実報酬・Episode-wise公平性の悪化を保証するものではない。Adam適用後も今回の対象外である。

[測定結果JSON](diagnostics/aggregation_relax_low_20261118.json) に、probe seed別結果、エージェント間cosine・衝突確率行列、個人目的への干渉行列、相殺量、checkpointハッシュと設定を保存した。個別方向を平均した値と既存 `core.fcgrad` 出力の最大絶対差は両runとも1.2e-7以下。6テストで方向の再構成、衝突と反転の検出、緩和による既存の不利益との区別、ゼロ勾配、条件付き割合の分母、checkpointを変更しないCLI測定を確認した。

再実行はSocialJaxディレクトリから、利用できるJAX環境で行う。出力は新しいファイルを指定する。

```bash
python algorithms/FCGrad/diagnose_aggregation.py \
  --checkpoint algorithms/FCGrad/runs/cleanup_separate_relax_low_seed30/final.pkl \
               algorithms/FCGrad/runs/cleanup_separate_relax_low_seed40/final.pkl \
  --output /tmp/fcgrad_aggregation.json
```
