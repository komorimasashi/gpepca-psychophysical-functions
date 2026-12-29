# GP-ePCAによる心理物理関数の個人差分析

個人別の心理物理関数を、関数形の違いとして要約するGP-ePCAの解析コード・データです。長方形の美的評定にはガウス過程回帰、シャンプーボトルの一対比較にはガウス過程選好学習を用います。

## 論文

小森政嗣・石橋英朗・田中翔  
「心理物理関数の形として個人差を捉える――ガウス過程事後分布集合の主成分分析」

Masashi Komori, Hideaki Ishibashi, and Sho Tanaka  
*Characterizing Individual Differences through Psychophysical Function Shape: Principal Component Analysis of Gaussian Process Posterior Distributions*

『心理学評論』採択（2026年12月15日）。[論文の図11点](paper/figures/)

掲載年・巻号頁・DOIは、書誌情報の確定後に追記します。

## 再分析版の対象

シャンプーボトルの一対比較で、カーネルの長さ尺度3個と事前分散の探索範囲を全条件で0.03〜200としました。数値計算を安定化したGPPL推定と閉形式GP-ePCAから、再分析稿の図1〜11と表1〜5を生成・検証します。

[再現手順](REPRODUCING.md)　[データの仕様](DATA.md)　[図表とプログラムの対応](docs/reproduction_map.json)　[表の照合結果](results/table_comparison.csv)

## 観測データから再計算する

Python 3.12とChromeまたはChromiumを使います。以下はmacOSでの実行例です。別添の保存モデルは不要です。実行時に同じフォルダ内の結果が更新されるため、比較用の元データを残す場合は新しく展開したコピーで実行してください。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-recorded.txt
.venv/bin/python -m pip install --no-deps --target .mpl311 matplotlib==3.11.1
FIG8_MPL_DIR=.mpl311 .venv/bin/python scripts/reproduce.py
```

図8だけは原稿作成時の描画環境に合わせています。ブラウザを使わない環境では末尾に `--no-browser` を付けると図6・7のPNG出力を省略し、両図の数値検査まで行えます。

- 再計算した図は `results/figures/`、比較元の図は [paper/figures/](paper/figures/) にあります。
- [表の照合結果](results/table_comparison.csv) には丸め前の値・表示値・原稿の値を記録します。図表の基準値は検査にのみ用います。
- 保存した数値だけを確認する場合は、Python標準ライブラリで `python3 scripts/check_inputs.py` と `python3 scripts/check_saved_tables.py` を実行できます。
- 長方形は参加者番号1〜20、一対比較は共通の匿名ID S01〜S12を使います。氏名との対応表は含みません。

## ライセンスと引用


解析コードと利用ドキュメントには [MIT License](LICENSE) を適用します。観測データ・保存モデル・論文本文・掲載図版は、コード用MITライセンスの適用範囲に含みません。これらの再利用条件は別途確認してください。

本解析を用いた研究では、上記論文を引用してください。
