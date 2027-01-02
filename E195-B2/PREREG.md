# mssfj E195-B2 固定診断
2027-01-02 JST。[固定仕様](https://github.com/mssfj/tdt/blob/c1052272f15b0d0d1784490e70706f75c59aae6a/E195-B1/DEBATE_E195_B2.md)全項を適用。事後記述のみ。B1退避SHAはrestore.sh。開発195000–3通常4ρ(.001,.01,.1,1)、確認195100–131通常と停止ρ1、各5巡、回帰とCE。開発の保存軌道は.001のみで他はtune最終利得照合。未保存の中間は再構成。追加データ・乱数・調整なし。
CPU単一、7200秒。bash restore.sh 後 bash run.sh blind で開発先頭各課題.001全5巡の値を出さずCPU×400+600、7200以上ならSTOP。順に bash run.sh audit、check、report。Python3.12 numpy2.3.5 scipy1.17.0。
各巡の真A候補は巡前C2固定。B1辞書順同値stay、無丸め。R>1は整数2内積>距離二乗で判別、表示比較tol 1e−9、再計算絶対誤差1e−10。d=0はstay含め別計数、R/Rimp空は空欄。改善と害は当該巡前各損失max(1,|L|)×1e−6超。障壁片側は親A基準1e−9倍以下、同時と脱出は1e−6倍超。二項両側95%Clopper-Pearsonは確認親単位。巡は非独立、追加検定なし。
候補配列はrounds.csv行順×(距離二乗,内積,真A利得)×辞書順81。利得正が改善。sel/bestは固定C2のC1射影/真A最良。localは巡前C1固定かつ同一更新後C2の損失−主巡後。main/onlyは親からの累積利得、onlyは別軌道でT再構成。summaryはmain/onlyのみ5巡終端平均、他は巡平均、can/miss/changed/harmは巡数、gapはR−Rimp定義域のみ。Qは既存Qの読取専用。
