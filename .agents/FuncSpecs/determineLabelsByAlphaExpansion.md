# determineLabelsByAlphaExpansion 関数

各画素・各ラベルのデータコストと4近傍の平滑化コストからマルチラベルMRFのエネルギーを構成し、α-expansionによって各画素へ割り当てる焦点スタック画像のラベルを決定する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 使用外部ライブラリ・モジュール

- NumPy: データコストとラベルマップの配列表現に使用する。
  - 呼び出し方: `import numpy as np`
- α-expansionでMRFを最適化するライブラリ:

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|各ラベル、各画素のデータコスト|
|smoothnessWeight|float|-|-|データ項に対する平滑化項の重み。数式上の`lambda`に対応し、呼び出し元から0.04を渡す|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|labelMap|np.ndarray|(H, W)|int|各画素へ割り当てた焦点スタック画像のインデックス|

ラベルの範囲は`0`以上`K - 1`以下とする。

## 目的関数

画素集合をV、4近傍の隣接画素組をE、画素pのラベルを`x[p]`とし、次のエネルギーを最小化する。

$$
E(x)
=
\sum_{p \in V} D_p(x[p])
+
\lambda \sum_{(p,q) \in E} |x[p]-x[q]|
$$

- `D_p(x[p])`は、画素pの座標を`(y, x)`、割り当てるラベルを`k = x[p]`としたとき、`dataCost[k, y, x]`から取得するデータ項である。
- 平滑化項は隣接画素のラベル差`|x[p] - x[q]|`とする。
- 同じ画像または焦点設定の順序が近い画像から隣接画素を取得するよう促す。

## 処理フロー

1. `dataCost`のshapeからラベル数Kと画像サイズH、Wを取得する。
2. 画像上の上下左右に隣接する画素から4近傍グリッドを構成する。
3. 隣接画素のラベル差へ`smoothnessWeight`を掛けた平滑化コストを構成する。
4. `dataCost`と平滑化コストからMRFの2項エネルギーを構成する。
5. α-expansionでエネルギーを最小化し、全画素のラベルを決定する。
6. ラベルをshape `(H, W)`の`labelMap`へ格納する。
7. `labelMap`を返す。

## 前提条件・例外

- `dataCost`は3次元の`np.ndarray`である。
- H、W、Kはすべて1以上である。
- `dataCost`の全要素は有限の数値である。
- `smoothnessWeight`は0以上である。
- 出力ラベルは0以上`K - 1`以下である。
- 入力型または各前提条件に違反した場合に送出する例外の型とメッセージ:

## テスト方法

### 個別テスト

- K、H、Wがすべて4以下の既知`dataCost`を使用する。
- 平滑化コストが隣接ラベル差と一致することを確認する。
- α-expansionの出力を、既知の最小エネルギーを与える`labelMap`と比較する。
- 出力の型、shape、ラベル範囲を確認する。

### 異常系テスト

- `None`と代表的な不適切な型を入力し、仕様で定めた例外を確認する。
- 不正な次元、空の次元、非有限値、負の`smoothnessWeight`について、仕様で定めた例外を確認する。

### 処理フロー目視チェックリスト

- [ ] `dataCost`からK、H、Wを取得している。
- [ ] 4近傍グリッドを構成している。
- [ ] データ項と平滑化項を欠けなく目的関数へ含めている。
- [ ] α-expansionの結果を`labelMap`として返している。

## 参考資料

- Holly Jackson et al., “Depth from Defocus via Direct Optimization,” 3.2節 Initialization。
- Supasorn Suwajanakorn et al., “Depth from Focus with Your Mobile Phone,” CVPR 2015, 5節 All-in-Focus Image Stitching。
