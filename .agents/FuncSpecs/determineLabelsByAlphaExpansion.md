# determineLabelsByAlphaExpansion 関数

各画素・各ラベルのデータコストと4近傍の平滑化コストからマルチラベルMRFのエネルギーを構成する。ラベル0から開始し、次のラベルを仮置きしたときに全体コストが減少する場合だけ採用することで、各画素へ割り当てる焦点スタック画像のラベルを決定する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-24）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`
- 入力dataCost: `const Eigen::Tensor<double, 3>&`、shape `(K,H,W)`、有限値、各次元は1以上。負の値も許容する。
- 入力smoothnessWeight: `double`、0以上の有限値。既定値は設定せず、渡された値を使用する。
- 戻り値: `std::pair<Eigen::MatrixXi, double>`。第1要素labelMapはshape `(H,W)`、ラベルは0以上K未満。第2要素currentCostは最終採用ラベルの総コスト（テスト用）。入力は変更しない。
- ユーザー指定のC++方針に合わせ入力チェックを省略し、前提条件は呼び出し側が保証する。不正入力の例外は保証しない。

```cpp
std::pair<Eigen::MatrixXi, double> determineLabelsByAlphaExpansion(
    const Eigen::Tensor<double, 3>& dataCost, double smoothnessWeight);
```

### C++版の処理フロー・目視確認

本文の処理フロー1〜11と目視チェック9項目を適用する。処理フロー2では入力チェックの代わりに呼び出し側が入力の参照可能性を保証する。

C++版の処理フロー11は、全候補の処理後にlabelMapとcurrentCostをこの順で返す。目視チェックの最終項目も、この2出力の返却順を確認する。Python版の戻り値は変更しない。

処理フロー4・8ではC++版calcTotalCost()関数の3要素tupleから先頭のtotalCostだけを取得する。dataTerm・smoothnessTermはラベル採否に使用しない。画素単位の仮置きと全体コストでの採否は、ともに厳密な不等号を使用する。同値の画素・同値の全体コストでは変更を採用せず、拒否後も次のラベルへ進む。

### C++版のテスト

- 配置: `src/other/test/determineLabelsByAlphaExpansionTest.cpp`。main()関数から全ケースを一括実行し、実関数と実際のcalcTotalCost()関数を使用する。既存のtest.cppは変更しない。
- 個別テスト1: K=1、データ`[[[3,1]]]`で全画素0を返す。
- 個別テスト2: データ`[[[1,1]],[[1,0]]]`・重み0で`[[0,1]]`。データコスト同値の画素は維持し、減少する画素だけ採用する。
- 個別テスト3〜4: 本文の1×2入力`[[[1,1]],[[0,2]]]`を重み2・重み1で評価し、総コスト増加・同値の両方で`[[0,0]]`を維持する。
- 個別テスト5: 上記へラベル2の`[[0,0]]`を追加し、重み2でも`[[2,2]]`となることを確認する。
- 個別テスト6: データ`[[[10,10]],[[1,5]],[[3,0]]]`・重み0で`[[1,2]]`。候補を初期ラベルではなく、現在の採用済みラベルと比較することを確認する。
- 個別テスト7: データ`[[[10,10]],[[0,0]],[[-1,1]]]`・重み2で`[[1,1]]`。採用後のcurrentCostを更新し、その後の総コスト増加を拒否する。
- 個別テスト8: 負のデータ`[[[-1,-1]],[[-2,-3]]]`・重み0.04で`[[1,1]]`となることを確認する。
- 個別テスト9: `(2,1,1)`のデータ`[[[2]],[[1]]]`・重み10で`[[1]]`。1画素の境界を確認する。
- 統合テスト1: calcTotalCost()関数の本文の2×2既知入力・重み0.04で`[[0,0],[1,1]]`を返し、初期総コスト10から6.08への減少を確認する。
- 各ケースで返却型・shape・ラベル範囲、入力保持、固定期待ラベル、既知の初期・最終コストを確認する。整数値・型・shapeは完全一致、コストは相対誤差0・絶対誤差1e-4以下で比較する。比較前に丸めない。
- 関連するcalcTotalCost()関数の専用C++テスト9件も実行する。
- 各ケースでpairの戻り値型、currentCostの固定期待値および返却labelMapをcalcTotalCost()へ入力した総コストとの一致を確認する。許容誤差は相対誤差0・絶対誤差1e-4。K=1、採用、拒否の各場合も対象とする。
- C++版は要素型double固定・入力チェック省略のため、Python版固有のfloat32入力・異常系ケースは適用しない。
- C++版initAIFImage()との小規模な接続確認は`src/other/test/initAIFImageTest.cpp`の統合テストで行う。未検証: 実写の鮮明領域選択精度。ラベル採否と総コストの統合確認は精度保証とは区別する。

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
- `dataCost`の全要素は浮動小数点型かつ有限値である。非負制限は追加しない。
- `smoothnessWeight`は`float`型で0以上の有限値である。NaN・正負の無限大は`ValueError`として拒否し、メッセージは`smoothnessWeightは有限値である必要があります`とする。有限性を負の値より先に検証する。
- 平滑化コストでは各画素の右隣と下隣だけを参照し、同じ隣接画素組を重複して加算しない。
- 出力ラベルは0以上`K - 1`以下である。
- `dataCost`と`smoothnessWeight`の入力条件違反は、`calcTotalCost.md`の例外表に記載した同じ型と日本語メッセージを使用する。本関数でも初期ラベル作成前に入力を検証する。

## テスト方法

### 個別テスト

- K、H、Wがすべて4以下の既知`dataCost`を使用する。
- 総コストの既知出力、隣接組の重複防止、画像端の扱いは`calcTotalCost.md`の個別テストで確認する。
- 候補ラベルのデータコストが現在のラベルより小さい画素だけへ、候補ラベルが仮置きされることを確認する。
- 仮置き後の全体コストが変更前より小さい場合に、仮置きしたラベルが採用されることを確認する。
- 仮置き後の全体コストが変更前以上の場合に、変更前のラベルが維持されることを確認する。
- 全候補ラベルの処理後に得られる`labelMap`を既知出力と比較する。
- 出力の型、shape、ラベル範囲を確認する。
- K=1では全画素0、画素のデータコストが同値ならその画素を維持することを確認する。
- 1×2の`dataCost = [[[1.0, 1.0]], [[0.0, 2.0]]]`では、重み2.0で総コスト増加、重み1.0で総コスト同値となり、どちらも`[[0, 0]]`を維持することを確認する。
- 上記にラベル2の`[[0.0, 0.0]]`を追加し、重み2.0でも最終的に`[[2, 2]]`となることで、拒否後も全候補を処理することを確認する。
- 負のデータコスト・float32要素も許容する。

### 異常系テスト

- `None`と代表的な不適切な型を入力し、仕様で定めた例外を確認する。
- 不正な次元、空の次元、非有限値、負の`smoothnessWeight`について、仕様で定めた例外を確認する。
- `smoothnessWeight`がNaN・正の無限大・負の無限大の場合はそれぞれ個別に入力し、`ValueError: smoothnessWeightは有限値である必要があります`と完全一致することを確認する。

### 統合テスト

- `calcTotalCost.md`に記載した2×2の既知入力を本関数へ渡し、初期総コスト10.0から仮置き後6.08となるラベル`[[0, 0], [1, 1]]`が採用されることを確認する。モックは使用しない。
- 焦点スタック画像`[[[[0.0, 0.0]]], [[[255.0, 255.0]]]]`を`initAIFImage()`へ入力し、実際のコスト計算・ラベル決定を通した出力が`[[[255.0, 255.0]]]`となることを確認する。これは小規模な呼び出し接続の検証であり、実写の鮮明領域選択精度とは区別する。

テストコードは`src/other/test/determineLabelsByAlphaExpansionTest.py`へ配置し、全ケースを1回で実行する。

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
