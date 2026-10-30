# determineLabelsByAlphaExpansion 関数

各画素・各ラベルのデータコストと4近傍の平滑化コストからマルチラベルMRFのエネルギーを構成する。ラベル0から開始し、次のラベルを仮置きしたときに全体コストが減少する場合だけ採用することで、各画素へ割り当てる焦点スタック画像のラベルを決定する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## 使用外部ライブラリ・モジュール

- NumPy: データコストとラベルマップの配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|各ラベル、各画素のデータコスト|
|smoothnessWeight|float|-|-|0以上の有限値である平滑化項の重み。数式上の`lambda`に対応し、呼び出し元から0.04を渡す|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|labelMap|np.ndarray|(H, W)|int|各画素へ割り当てた焦点スタック画像のインデックス|

ラベルの範囲は`0`以上`K - 1`以下とする。

## 総コストの評価

`calcTotalCost()`へ評価するラベルマップを渡し、データ項と重み付き平滑化項の総和を取得する。初期ラベルマップと仮置きしたラベルマップは、同じデータコスト・重みで評価する。隣接画素組リストの作成、右隣・下隣の重複しない集計と計算式の詳細は`calcTotalCost.md`へ分離する。

## 処理フロー

1. `dataCost`のshapeからラベル数Kと画像サイズH、Wを取得する。
2. 入力された`dataCost`から、全ラベルの全画素のデータコストを参照できることを確認する。
3. shape `(H, W)`の全画素へ初期ラベル`0`を設定した`labelMap`を作成し、現在のラベル番号`n`を`0`とする。
4. `calcTotalCost(dataCost, labelMap, smoothnessWeight)`を呼び出し、初期ラベルマップの総コストを`currentCost`として取得する。
5. `n + 1`が`K - 1`以下の場合、`labelMap`を複製して`temporaryLabelMap`を作成する。
6. 各画素座標`(y, x)`について、現在のラベルの`dataCost[labelMap[y, x], y, x]`と、候補ラベル`n + 1`の`dataCost[n + 1, y, x]`を比較する。
7. 候補ラベルのデータコストが現在のラベルより小さい場合は、`temporaryLabelMap[y, x]`へ`n + 1`を仮置きする。候補ラベルのデータコストが現在のラベル以上の場合は、現在のラベルを維持する。
8. `calcTotalCost(dataCost, temporaryLabelMap, smoothnessWeight)`を呼び出し、仮置き後の総コストを`temporaryCost`として取得する。
9. `temporaryCost < currentCost`の場合は、`temporaryLabelMap`を`labelMap`として採用し、`temporaryCost`を`currentCost`へ保存する。`temporaryCost >= currentCost`の場合は、変更前の`labelMap`と`currentCost`を維持する。
10. `n`へ1を加え、`n + 1`が`K - 1`以下である間、処理フロー5から9を繰り返す。
11. 全候補ラベルの処理後、shape `(H, W)`の`labelMap`を返す。

## 使用関数の呼び出し

### `calcTotalCost`

指定ラベルマップのデータ項と重み付き平滑化項を合計する。ラベルの更新や採否判定は行わない。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcTotalCost.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|親関数へ入力されたデータコスト|
|labelMap|np.ndarray|(H, W)|int|初期または仮置きしたラベルマップ|
|smoothnessWeight|float|-|-|親関数へ入力された0以上の有限値である平滑化項の重み|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|totalCost|float|-|-|渡したラベルマップの総コスト|

```python
currentCost = calcTotalCost(dataCost, labelMap, smoothnessWeight)
temporaryCost = calcTotalCost(dataCost, temporaryLabelMap, smoothnessWeight)
```

上記の2行はそれぞれ処理フロー4と8で実行する。同じ`dataCost`と`smoothnessWeight`を渡し、総コストの大小比較とラベルの採否判定は本関数が行う。

## 前提条件・例外

- `dataCost`は3次元の`np.ndarray`である。
- H、W、Kはすべて1以上である。
- `dataCost`の全要素は有限の数値である。
- `smoothnessWeight`は`float`型で0以上の有限値である。NaN・正負の無限大は`ValueError`として拒否し、メッセージは`smoothnessWeightは有限値である必要があります`とする。有限性を負の値より先に検証する。
- 平滑化コストでは各画素の右隣と下隣だけを参照し、同じ隣接画素組を重複して加算しない。
- 出力ラベルは0以上`K - 1`以下である。
- 入力型または各前提条件に違反した場合に送出する例外の型とメッセージ:

## テスト方法

### 個別テスト

- K、H、Wがすべて4以下の既知`dataCost`を使用する。
- 総コストの既知出力、隣接組の重複防止、画像端の扱いは`calcTotalCost.md`の個別テストで確認する。
- 候補ラベルのデータコストが現在のラベルより小さい画素だけへ、候補ラベルが仮置きされることを確認する。
- 仮置き後の全体コストが変更前より小さい場合に、仮置きしたラベルが採用されることを確認する。
- 仮置き後の全体コストが変更前以上の場合に、変更前のラベルが維持されることを確認する。
- 全候補ラベルの処理後に得られる`labelMap`を既知出力と比較する。
- 出力の型、shape、ラベル範囲を確認する。

### 異常系テスト

- `None`と代表的な不適切な型を入力し、仕様で定めた例外を確認する。
- 不正な次元、空の次元、非有限値、負の`smoothnessWeight`について、仕様で定めた例外を確認する。
- `smoothnessWeight`がNaN・正の無限大・負の無限大の場合はそれぞれ個別に入力し、`ValueError: smoothnessWeightは有限値である必要があります`と完全一致することを確認する。

### 統合テスト

- `calcTotalCost.md`に記載した2×2の既知入力を本関数へ渡し、初期総コスト10.0から仮置き後6.08となるラベル`[[0, 0], [1, 1]]`が採用されることを確認する。モックは使用しない。

### 処理フロー目視チェックリスト

- [ ] `dataCost`からK、H、Wを取得している。
- [ ] 全画素へ初期ラベル0を設定している。
- [ ] 初期ラベルを設定した後、`calcTotalCost()`の戻り値を`currentCost`として受け取っている。
- [ ] 候補ラベル`n + 1`のデータコストが現在のラベルより小さい画素だけへ候補ラベルを仮置きしている。
- [ ] 仮置きラベルの作成後、`calcTotalCost()`の戻り値を`temporaryCost`として受け取っている。
- [ ] 2回の総コスト評価へ同じ`dataCost`と`smoothnessWeight`を渡している。
- [ ] 仮置き後の全体コストが変更前より小さい場合だけ、仮置きしたラベルを採用している。
- [ ] ラベルを0から`K - 1`まで順番に処理している。
- [ ] 全候補ラベルの処理後に`labelMap`を返している。

## 参考資料

- Holly Jackson et al., “Depth from Defocus via Direct Optimization,” 3.2節 Initialization。
- Supasorn Suwajanakorn et al., “Depth from Focus with Your Mobile Phone,” CVPR 2015, 5節 All-in-Focus Image Stitching。
