# Shampoo Bottle Harmonic Reconstruction Source

このフォルダは、最大値などの PC 座標を `pcscore` に入れて、シャンプーボトル形状の軌跡を復元する R コード一式の保管コピーです。

## Files

- `tanakakanatama.R`
  - `pcscore` に主成分得点を入力し、`rotation.csv` / `mshape.csv` / `sdev.csv` を使って輪郭座標 `xcor`, `ycor` を復元するソース。
- `rotation.csv`
  - PCA rotation/loadings。
- `mshape.csv`
  - 平均形状係数。
- `sdev.csv`
  - 主成分の標準偏差。

## Note

元コードでは以下の行に最大値の PC 座標を入れる想定です。

```r
pcscore <- c(2, -1.43, 0.85, rep(0, 21))
```

コメントにある通り、第二主成分の符号は逆にする前提のようです。
