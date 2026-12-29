# Shampoo Bottle Harmonic Reconstruction Source

シャンプーボトルの輪郭を復元するための係数とRコードを収録しています。[データの仕様と出典](../../DATA.md)もご参照ください。

このフォルダのCSVとJSONには [CC BY 4.0](../../LICENSES/CC-BY-4.0.txt) を、`tanakakanatama.R` とこのREADMEには [MIT License](../../LICENSE) を適用します。

## Files

- `tanakakanatama.R`
  - `pcscore` に主成分得点を入力し、`rotation.csv` / `mshape.csv` / `sdev.csv` を使って輪郭座標 `xcor`, `ycor` を復元するソース。
- `rotation.csv`
  - PCA rotation/loadings。
- `mshape.csv`
  - 平均形状係数。
- `sdev.csv`
  - 主成分の標準偏差。
- `base_payload.json`
  - 対話的な可視化に使う輪郭復元係数と矢印の設定。

## Note

元コードでは以下の行に最大値の PC 座標を入れる想定です。

```r
pcscore <- c(2, -1.43, 0.85, rep(0, 21))
```

コメントにある通り、第二主成分の符号は逆にする前提のようです。
