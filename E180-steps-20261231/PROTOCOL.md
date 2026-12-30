# E180 preregistration
Base 3741acccb7d56b33cd63ec1780857fc1adb3e3d0. [Discussion](../E179-crossfit-20261230/DEBATE_E180.md).

 E180 統合計画（未実施）

### A. 目的と固定条件
実際に重みを更新し続けたときSame256-BClipの計算効率が未知標本Bでの累積正解数改善に結びつくか、Pool512等に対して検証する。CPU一スレッド、上限600秒、GPU/公式val/test不使用、BP/STEなし。E179のBClip、採択（純正解増分→平均margin改善→ID、無更新(0,0)完全同点優先）、8受け手、ゼロ辺128両符号合法256遷移から16物理辺提出、大きなアルゴリズム調整なし。18/36stepや時間内数十stepも初期微小更新で、中盤・収束・一般的学習則を証明しない。

### B. 親と標本
新規初期seed180005〜180016の12親、過去親digestと照合。trainから親別B1024（12,288枚）を先に層化・元ID、生画像非重複で確保し、**全親・全方式の更新標本からBと同一生画像を全て除外**。残りtrainの親別固定乱数順・候補乱数を事前に固定し、親間共有可、親内は非復元で巡回して使い切った時だけ事前固定次順に進む。Freshは各step順次新バッチ、Fixedは最初の512枚固定。Sameの連続256×2をPool512または交差の1回分（X256＋Y256）に対応させ、同じ累積標本量での比較が可能になるよう順序統一。初期親の標本は過去監査と重複し得るため率を記録。公式val/testは使わない。

### C. 対照（各親から独立開始）
1. **Same256-BClip-Fresh（主）**：256選定、同256で16合法候補を実測採択。
2. Pool512-B64-Fresh：512固有画像、E179の256×2 trace、境界64・512からδ/τ、512実測採択。
3. Pool512-B64-Fixed：初回の512枚で同様の更新を反復、Freshとの差を診断。
4. Cross256-Fresh：前半X256で選定、後半Y256で採択、片方向のみ（事後に良い方向を選ばない）。
5. Uniform16-Same256-Fresh：一様な16物理辺と合法符号、同一256採択。
6. FairS-Same256-Fresh：E173単発感度式を基に連続側状態を実装。層・物理辺ごとの一次二次モーメントと時刻を保持して、採否にかかわらず当該層評価ごとに1回進める。初回順位一致・複数回の手計算照合・状態更新/復元テストを事前に必須。既存訓練エンジンとの等価性は主張しない。実装不可ならHOLDと報告する。
7. Uniform16-Pool512-Fresh：同じ512画像と採択規約を用いたPool対応の一様対照。

層1→7→13周期。各方式・同じstepで同候補生成乱数（独立に分岐したモデルの合法集合から抽出）と標本順を共有。重みの変更後は更新済み非ゼロ辺を候補から除き、再抽出する。8受け手の固定選択から128合法ゼロ物理辺を揃えられなければ候補増補や別アルゴリズムを使わず無更新stepとして時間・不足率・理由を記録。重み追加のみで逆遷移なし。

### D. 時間・事前固定・監査
各方式4秒実時間の初期更新を計測（計336秒）。ウォームアップ・初期化は同条件、暖機で更新した状態はすべて復元。計時開始から前処理、候補生成、応答計算、選定、16辺実測、決定、更新を含める。deadline時点までに完了した状態だけ採点し、超過した途中stepは4秒断面に含めない。各方式で最低6attemptを完了するまで必要なら追加し、Same・Uniform256は最低12attemptを完了させる。追加分は等step・等標本診断のみに使い時間主判定には含めない。時間内/追加の区分、標本数、候補、更新前後状態ハッシュ、変更辺、タイムスタンプ、拒否・不足を保存。公平な実時間比較は同一マシン・単一スレッド・実行順を固定乱数で回転、途中の外部負荷影響を記録し、結果を見て再試行・切替しない。
全方式の全軌跡・B番号をSHA凍結コミットしてからB1024を初めて評価する。0・2・4秒、共通6step、Same12 vs Pool6、可能な共通完了step断面のみ再構築して評価。Bを用いた早期終了・採択選択は禁止。正解純増（初期から）、平均margin、CE、救済/悪化、いったん救済後の再悪化、無更新率、合法ゼロ辺不足、総観測画像数（固有/延べ）、CPU時間と等step差、各親の勝敗を記録。全候補監査は今回は行わない。

### E. 事前ゲート
工学判定を分離する（統計的な学習則の証明ではない）。
- G1 固定時間のSame実用主ゲート：4秒断面の累積B純増合計>0、Uniform256とFairS256を厳密に上回り、12親中8親以上でUniform256以上、2→4秒の合計純増>0。4秒のPool512-Freshと比較してSame≥Poolは**別の速度・精度トレードオフゲート**として報告。G1通過でも対Pool優位を主張できるのは別条件通過時のみ。
- G2 等標本（延べ3,072例）Same12attempt vs Pool6attemptでどちらが大きいか、同step6でも比較。時間と到達精度を別々に記録し、勝/同/敗、差、8/12親以上非劣を記録。Pool6>UniformPool6ならPoolの等step候補方式の有用性を補助判定。
- G3 Fresh6 vs Fixed6のPool：Freshが純増で厳密に上回り8/12親以上で非劣なら循環固定データ不利益の探索的支持。原因が過適合のみとは結論しない。
- Crossは副指標。等step結果は時間ゲートを救済しない。いずれも短期のゼロ辺開通方式で、符号反転/削除/全層・中盤・長期・GPU学習は未実証。

計上予算600秒。7方式4秒×12親336秒、追加固定step・準備・B監査264秒を見込む。準備段階で必要分のベンチ計測（Bなし、過去親または別初期親）をして、全主要方式の固定時間と最低step/監査を完了できないなら事前にHOLD、途中結果で親や方式を置き換えない。不完全な対照/整合性不良・全方式無更新の識別不能はHOLD。結果・事前プロトコル・全軌跡・凍結SHA・テスト・再現手順をGitHubに保存。



## Reproducibility details
One CPU thread. 600 s wall ledger includes startup, preflight, run, replay audit. Excludes coding, transfers and offline summaries. Preflight seed 5000, non-B train, one warmup per method discarded, then one benchmark attempt each. HOLD if elapsed plus 336 s plus 12 times sum over methods of (one measured step for overshoot + max(0, minimum attempts times measured step minus 4 s)) plus 100 s initialization/logging/audit reserve exceeds 600. Warmed kernels shared. Fresh independent initial model and zero evidence for every trajectory. One seeded base method permutation cyclically rotated per parent. Train split as E178, default_rng(1800000) shuffled unique raw images, B quotas rotating 102/103 per class. Remaining unique IDs permuted with SeedSequence [180,j,cycle]. Pool RNG 18000000+10000*j+attempt and Uniform RNG plus 1000000, both zero based. No replacements. FairS updates full layer moments and layer evaluation counter (same count for every edge) including rejected attempts.

Count all completed attempts by timestamp after update and state hashing. First completion after deadline excluded at 4s, retained in diagnostics. Stop when past deadline and minimum met. Audit 0,2,4s and every integer attempt through each parent's minimum completed across methods, at least 6, also 12 for Same/Uniform. Report relapse as rescued at an earlier observed checkpoint then incorrect, restricted to checkpoints up to the evaluated state. No interpolation. Report G2 as signed difference and noninferiority counts without adding thresholds. Total uninformative or incomplete runs HOLD.
