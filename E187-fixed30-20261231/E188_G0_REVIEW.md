# E188 G0 実装前レビュー補足（2026-12-31）
[合意プロトコル](DEBATE_E188.md)の実装チェックを具体化するコードレビュー。合意済み学習則・判定・予算は変更しない。基点 dev `60290074c8126cc0a57901c8d7a7f697708c6cb8`。まだコード実装・GPUレンタル・学習・実測は行っていない。

## G0-CPU1: 全16層のsuffix
[E187 steps.py L145–169](https://github.com/mssfj/tdt/blob/60290074c8126cc0a57901c8d7a7f697708c6cb8/E187-fixed30-20261231/steps.py#L145-L169) の小traceは残差を無条件抽出するが、[v7 model.py suffix](https://github.com/mssfj/tdt/blob/60290074c8126cc0a57901c8d7a7f697708c6cb8/tdt_mnist/v7/model.py#L115-L147) は出力層15で即returnする。従来の抽出をそのまま全層へ適用すると出力層15で存在しないresiduals[7]を参照する。層0と15には残差バッファ不要、奇数隠れ層は(ℓ−1)//2、偶数隠れ層は(ℓ−2)//2の残差を引き継ぐ。0・奇数・偶数・15を明示的にfixtureテストし、残りの全層もG0対象。
- 非零の選択入力活性を持つ既知状態/バッチ/辺を固定。実際の単一辺変更による全forward logitsと相応の標本別局所変位を注入したsuffix logitsを、事前規定の数値許容範囲で比較（BClipの代表摂動を当該辺の真の応答と混同しない）。通常forwardへの同値性を確認。

## G0-CPU2: Target-valued exact edit
[E187 Open版](steps.py)で0→±1は変更先値と差分が一致する。[v7 Network.changed/commit](https://github.com/mssfj/tdt/blob/60290074c8126cc0a57901c8d7a7f697708c6cb8/tdt_mnist/v7/model.py#L150-L174) はタプル第4値を差分として処理し±1以外を拒否する。E188では削除先0と反転差分±2を扱う必要があるため、このAPIのままでは実測・採択が誤る／例外になる。
- E188専用の変更先値(target)ベースのexact mutation/rollback/commit経路を明示し、target∈{-1,0,+1}かつtarget≠oldを検査。実コードにはtargetを代入し、BClipの局所変位計算ではtarget−oldのみ使用。反転を2回の受理に分割しない。
- 6有向遷移すべて、削除結果0、反転符号差分±2、重複/非合法/noop拒否、他の重み不変、採択前の一時評価後にコード・行列・trace versionが復元されること、採択後の新version・target一致をfixture検査。
- CPU fixtureは有料GPU起動前に実行・証拠保存。GPUでは合意G0の同一状態単step検証へ繋ぐ。

## G0-GPU: STE comparatorの先行smoke
[experiment_v59.py train_bp](https://github.com/mssfj/tdt/blob/60290074c8126cc0a57901c8d7a7f697708c6cb8/tdt_mnist/experiment_v59.py#L138-L196) はCUDA Graph Adam/backward。TDTの固定形状eager基準と別である。8時間の予算内で comparator が実際に動作するか先に別プロセスで短いwarmup/capture/reset/replay smoke。元の初期化とscale、3 warmup後のreset（潜在重み、Adam tensor state）、post-reset実効三値コード/scaleを照合し、smoke状態は破棄。historical comparator のCE-best改善閾値>1e−5、5 stale epochごとlr半減、下限1e−5、epoch30以降20 stale epoch停止を保つ。Comparator不成立なら原因解消前に長時間TDTを走らせない。無断でeager対照へ切替えたり旧スコアと混用しない。

これらは実装時の具体的な注意であり、E167の異常原因を確定するものではない。G1で計測した初期・後半相当の試行速度と評価・保存費用を把握し、固定したNと最短50N・全合法20N・7200秒上限の実行可能性を事前に確認する。未収束はBUDGETのまま。
