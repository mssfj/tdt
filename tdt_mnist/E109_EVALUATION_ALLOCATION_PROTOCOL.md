E109 評価バッチ配分（2026-09-21事前登録）
E108 failed_short_screen後に実施。原初期化seed0、各30秒。ReLU/9×10/99954三値/16層/A8/固定scale、B128 radius.05 RMS感度、nested32、逆伝播/STE/潜在連続重みなし。
対照rmsは候補選択128・独立guard128、select512は選択512・guard128、guard512は選択128・guard512。感度推定batch128は固定。全方式毎step同じ1152件非復元抽出、proposal先頭128、selection区間128:640の先頭sb、guard区間640:1152の先頭gb、各役割非重複。guardは選択した1候補が厳密CE改善するときのみ採用。追加評価forwardを実時間/workに含む。
全16層既存感度監査に加え、実サイズの選択全7候補/guard2候補CEを独立通常full forwardと1e-6未満で照合、統計reset。準備監査時間別記、学習前ソース凍結。
5秒間隔validation CE最小checkpoint（初期含む）。対照+0.30pp以上かつ低CEの候補から最小CEを選び独立原初期化seed1/2各30秒比較、双方高精度/低CEが必要。未達は長時間なし。test0。短時間改善は最終精度改善ではない。
