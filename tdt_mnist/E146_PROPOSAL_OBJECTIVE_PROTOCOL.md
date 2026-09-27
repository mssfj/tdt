# E146 提案感度の目的関数比較（結果取得前固定）
2026-09-26ユーザー指示：候補生成側を変える比較。
CE/softplus/sigmoidの有限差分感度のみ変更。softplus(max非正解−正解logit)、sigmoid(同差)、温度1。共通MarginMomentEngine（E96保存ソースとhash一致）を使う。CE経路は既存MomentVectorEngineとの全16層出力/勾配の厳密一致を確認。
元E132/E133 moment_control lastの3親×3方式各60秒。全方式親コード・scale・全EMA/tをcarry。目的変更後もCE由来の統計を同じ状態から引き継ぐため旧目的履歴が混ざる短期切替比較。reset/再warmupは行わない。
生成CE感度RMS/softplus感度RMS/sigmoid感度RMS、共通P8192/radius.01/k0/1/2/4/8/16/32、三値・16層・固定scale。抽出1465000+seed、方向1466000+seed。選択は共通S8192誤分類数最小（同点stay優先）、採否は全train50000の誤分類数厳密減少。CE veto/分割非悪化条件なし。目的以外の提案構造は変更しない。
E96の1親reset/CE採否/CE-best主判定では未達だったが、現在の3親carry/精度採否/固定時間終端では未検証。E138/E139は生成固定・採否変更で別実験。
主判定：固定60秒終端精度で対CE平均+.04pp以上・全seed非悪化・親平均非悪化を主chunk256/別8192双方で満たせば確認候補。CE改善は必須でない。固定16/32試行とCE-bestは副比較。最終採用/長期開始なし。
各目的graph構築/前処理/監査は時計外で費用明記、提案/選択/採否/記録/検証は時計内。独立NumPy目的式監査、全層graph/eager正逆、carry復元とEMA/t、CPU候補と採否、全checkpoint再構成、終端再測定、全選択train両形状・全採択検証両形状・採択差望遠和・入力ソースhash・ZIPを監査。E143同様の4群集計は記録するが採否不使用。
検証は採否に不使用、test/diagnostic未使用。2400秒上限・失敗自動再試行なし。完了報告まで追跡。
