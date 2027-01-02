# E195-A 確定事前登録
PROTOCOL.md の分割保留を safe.sha256 のコミット時に解除し全条件を固定する。親Dot提供の固定規則（d7cb8ba59b0aae040323192e7e1418acf56dce74由来）を safe.py で再現し、E193の5120と新規7168を除外。split.log は件数と順序つき little endian int64 SHA256、safe.sha256 はソート済み十進1行1IDのLFテキストSHA256。OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python safe.py で再生成。予約はID操作のみ。原データの全体ハッシュ確認以外、使用する例だけを抽出する。反例と合成fixtureで固定済みの設定を盲校正で変えない。
