# initAIFImage 関数

焦点スタックの各画素について最も鮮明な画像を選択し、選択結果が空間的に不連続になりすぎないようにマルチラベルマルコフランダムフィールド（MRF）問題として最適化する。最適化したラベルに対応する焦点スタック画像の画素をつなぎ合わせ、Depth from Defocusの交互最小化で使用する初期AIF（All-In-Focus）画像を作成する。

配置ファイル名: `depthFromDefocus.py`
使用言語: Python

## C++版（2026-11-24）

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`、実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- `std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXi> initAIFImage(const FocalStack& focalStack, double smoothnessWeight = depthFromDefocusDefaults::smoothnessWeight);`
- 入力画像は`(K,C,H,W)`。戻り値はinitialAIFImage（`(C,H,W)`のTensor）、labelMap（`(H,W)`のMatrixXi）の順。画素値は元画像の0〜255、ラベルは0以上K未満。全入力プロパティは変更しない。
- 継続中のC++変換方針に従い入力チェックは省略し、本文の前提条件を呼び出し側が保証する。Python固有の例外テストは適用しない。
- 本文の処理フロー1〜8・目視チェック9項目を適用する。フロー3ではcalcDataCostのpairの第1要素dataCost、フロー4ではdetermineLabelsByAlphaExpansionのpairの第1要素labelMapを受け取る。テスト用sharpness・currentCostは本関数では使用しない。
- smoothnessWeightは0以上の有限値で、省略時は0.04。処理フロー4では受け取った引数をそのままラベル決定へ渡す。入力条件は呼び出し側が保証する。
- C++の既定値はヘッダのinclude直後の`depthFromDefocusDefaults`へ集約する。`smoothnessWeight=0.04`と`mu=13.0`を変更可能なinline double変数で定義する。ヘッダを読み込んだ別ファイルから代入でき、各関数のデフォルト引数は呼び出し時の値を参照する。明示引数を渡した場合はその引数を使用する。GaussianのmuはcalcDataCostの呼び出し先の既定値を使用し、半径・サイズはmuから算出する。
- C++版の処理フロー8は「initialAIFImageとlabelMapの順で返す」とする。目視チェックの最終項目も2出力の返却順を確認する。Python版の戻り値は変更しない。

### C++版のテスト

- `src/other/test/initAIFImageTest.cpp`で実関数と実補助関数を使用し、一括実行する。
- ユーザー指定の表示プログラムは`src/convertC++/test.cpp`へ配置する。個別3と同じ指定入力を準備し、呼び出し前に`depthFromDefocusDefaults::mu = 1.0`、`depthFromDefocusDefaults::smoothnessWeight = 0.5`を設定する。実関数は引数を省略して呼び、initialAIFImageをチャネル別の3×3行列、labelMapを3×3行列として表示する。期待出力は個別3と同じ。
- 個別1: 1枚・2チャネル・2×3画像をそのまま返す。座標・チャネル対応を確認する。
- 個別2: 2枚・1画素（10と200）のコスト同値で、初期ラベル0の画素10を返す。
- 個別3: 指定入力`(K,C,H,W)=(2,2,3,3)`へK・C・行・列の順に1〜36を格納し、focalLength=0.05、focusDistance=[1,2]、apertureDiameter=0.01、pixelSize=5e-06、smoothnessWeight=0.5を渡す。imageHeight・imageWidthは画像から3として設定される。initialAIFImageの各チャネル（C=0は19〜27、C=1は28〜36の3×3行列）と全要素1のlabelMapを表示し、固定期待値と比較する。
- 統合1: ゼロ画像と255画像の`(2,1,1,2)`スタックから、実勾配・Gaussian集約・総コスト評価を通して255画像を返す。
- 統合2: calcDataCostTest.cppの`(2,2,2,3)`既知入力では、記録済みの固定期待コストが全画素で1枚目の方が小さいため、1枚目を返す。本文の「2枚目」はこの入力のC++版には適用しない。
- 統合3: `(2,1,1,128)`の合成画像。画像0は左64画素に`0,0,255,255`の繰り返し、右半分は0。画像1は画像0の左右反転。左半分を画像0、右半分を画像1から合成した既知AIF画像と比較する。独立Decimal計算（60桁）のコストは初期2.1409022600987074、採用後0.8172926478260714。実Gaussian半径26・平滑化重み0.04で、領域の改善が境界コストを上回るサイズを使用する。小規模な単純計算の個別テストとは区別する。
- 各ケースでTensorの型・shape・有限性・値域、固定期待画像との一致（rtol=0、atol=1e-4）、FocalStackの全プロパティ保持を確認する。
- 追加出力labelMapの型・shape・範囲と固定期待値の完全一致も確認する。個別1〜2・統合2では全画素0、個別3・統合1では全画素1、統合3では左64画素0・右64画素1を期待する。
- 統合4: 統合3の入力でsmoothnessWeightを0.04と明示し、省略時と同じ固定期待画像・ラベルと比較する。
- 統合5: 同じ入力で重み10を明示し、境界コストがデータコストの改善量を上回るため、全ラベル0と画像0を返すことを確認する。引数の下位関数への伝達を数値的に検証する。
- 統合6: 別ファイルから公開設定smoothnessWeightへ10を代入し、引数を省略した実関数が全ラベル0と画像0を返すことを確認する。実行後に元の設定値へ戻す。関数・戻り値の差し替えは行わない。
- calcDataCost・determineLabelsByAlphaExpansion・calcTotalCostの専用C++テストも実行する。
- 未検証: 実写の鮮明領域選択精度。合成入力の領域別選択・接続確認は実写の精度保証の代用とせず、実写の既知AIF画像を持つ評価データによる検証を残す。

## 使用外部ライブラリ・モジュール

- NumPy: 焦点スタック、鮮鋭度、ラベルおよび初期AIF画像の配列表現に使用する。
  - 呼び出し方: `import numpy as np`

## 使用独自クラス

- クラス名: `FocalStack`
- 仕様書: `myUniqueClass.md`
- 用途: 焦点設定の異なるK枚の画像と撮影時の光学パラメータを保持する。

## 引数

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|focalStack|FocalStack|-|-|焦点設定の異なるK枚の画像と撮影時の光学パラメータ|

## ハイパーパラメータ

記述箇所: `depthFromDefocus.py`

|パラメータ名|型|デフォルト値|説明|
|---|---|---|---|
|平滑化項の重み `smoothnessWeight`|float|0.04|数式上の`lambda`に対応し、データ項と平滑化項の寄与を調整する非負の係数|
|Gaussianパッチの標準偏差 `mu`|float|13|各画素周辺の鮮鋭度を集約するときに使用するGaussian重みの標準偏差|
|Gaussianパッチ半径 `patchRadius`|int|26|`2 * mu`で求めるパッチ半径|
|Gaussianパッチサイズ `patchSize`|int|53|中心画素を含む一辺の長さ。`2 * patchRadius + 1`で求める|

## 戻り値

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|initialAIFImage|np.ndarray|(C, H, W)|float|最適化した各画素のラベルに対応する焦点スタック画像から画素を取得して構成した初期AIF画像|

## 処理フロー

1. `focalStack.img`からshape `(K, C, H, W)`の焦点スタック画像を取得する。
2. `focalStack.img.shape`から画像枚数K、チャネル数C、高さH、幅Wを取得する。
3. `calcDataCost()`へ`focalStack`を渡し、全画像の全画素について各ラベルのデータコストを格納した`dataCost`を取得する。
4. `determineLabelsByAlphaExpansion()`へ`dataCost`と平滑化項の重み`smoothnessWeight`を渡し、各画素へ割り当てる画像インデックスを格納した`labelMap`を取得する。
5. shape `(C, H, W)`の`initialAIFImage`を作成する。
6. 各画素座標`(y, x)`について、`labelMap[y, x]`が示す画像インデックスを取得する。
7. `focalStack.img[labelMap[y, x], :, y, x]`から同じ画素座標にある全Cチャネルの画素値を取得し、`initialAIFImage[:, y, x]`へ格納する。
8. `initialAIFImage`を返す。

## 使用関数の呼び出し

### `calcDataCost`

焦点スタックから、全画像の全画素について各ラベルのデータコストを計算する。詳細は`calcDataCost.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `calcDataCost.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|focalStack|FocalStack|-|-|データコストを計算するK枚の焦点スタック画像|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|K枚の各画像について、全画素のデータコストを格納した配列|

```python
dataCost = calcDataCost(focalStack)
```

`dataCost[k, y, x]`は、画像座標`(x, y)`へ焦点スタック画像`k`のラベルを割り当てる場合のデータコストを表す。

### `determineLabelsByAlphaExpansion`

データコストを用いてα-expansionを行い、各画素へ割り当てる焦点スタック画像のラベルを決定する。詳細は`determineLabelsByAlphaExpansion.md`を参照する。

記述ファイル名: `depthFromDefocus.py`
仕様書: `determineLabelsByAlphaExpansion.md`

#### 入力

|引数名|型|shape|要素の型|説明|
|---|---|---|---|---|
|dataCost|np.ndarray|(K, H, W)|float|各ラベル、各画素のデータコスト|
|smoothnessWeight|float|-|-|データ項に対する平滑化項の重み。数式上の`lambda`に対応し、0.04を渡す|

#### 出力

|戻り値名|型|shape|要素の型|説明|
|---|---|---|---|---|
|labelMap|np.ndarray|(H, W)|int|各画素へ割り当てた焦点スタック画像のインデックス|

```python
labelMap = determineLabelsByAlphaExpansion(
    dataCost,
    smoothnessWeight,
)
```

`labelMap[y, x]`は、初期AIF画像の座標`(x, y)`へ使用する焦点スタック画像のインデックスを表す。ラベルの範囲は`0`以上`K - 1`以下とする。

## 前提条件・例外

- `focalStack`は`FocalStack`のインスタンスである。
- 焦点スタックには1枚以上の画像が含まれる。
- 焦点スタックの全画像は、同じ高さ、幅およびチャネル数を持つ。
- `focalStack.img`はshape `(K, C, H, W)`の4次元配列である。
- K、C、H、Wはすべて1以上である。
- 焦点スタックは同一シーンを同一視点から撮影し、画素位置が画像間で対応している。
- 焦点スタックの画像は、合焦距離が近い順または遠い順に並んでいる。
- 入力画像の画素値は0以上255以下である。
- 出力画像の画素値は0以上255以下である。

入力条件に違反した場合は`raise`で例外を送出し、日本語のメッセージを設定する。

|条件|例外|メッセージ|
|---|---|---|
|`focalStack`が`None`|`TypeError`|`focalStackにNoneは指定できません`|
|`focalStack`が`FocalStack`以外|`TypeError`|`focalStackはFocalStack型である必要があります`|
|焦点スタックの画像枚数Kが0|`ValueError`|`焦点スタックには1枚以上の画像が必要です`|
|`focalStack.img`が4次元でない|`ValueError`|`focalStack.imgは(K, C, H, W)の形状である必要があります`|
|Kは1以上で、C、H、Wのいずれかが0|`ValueError`|`画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります`|
|画素値が0未満または255を超える|`ValueError`|`画像の画素値は0以上255以下である必要があります`|

## テスト方法

### 配置・段階的実装

- テストを`src/other/test/initAIFImageTest.py`へ記述し、`.venv/bin/python src/other/test/initAIFImageTest.py`で一括実行する。
- `initAIFImage()`、`calcDataCost()`、`calcPixelGradientStrength()`、`calcGaussianWeightedSharpness()`、`makeGaussianWeight()`、`determineLabelsByAlphaExpansion()`、`calcTotalCost()`は実装済みとする。
- `calcDataCost()`は実際の勾配計算・Gaussian重み生成・集約を通してshape `(K, H, W)`のコストを返す。独立した高精度計算の既知出力と`rtol=0.0`、`atol=1e-4`で比較する。
- `determineLabelsByAlphaExpansion()`は実際の総コスト比較でshape `(H, W)`のラベルマップを返す。全ラベルのコストが同じ場合は初期ラベル0を維持する。
- テスト中に呼び出し先をモックへ置き換えず、実関数を使用する。
- 1枚の既知画像では同じ画像を返すことを確認する。既存の2枚・2チャネル・2×3画素のテスト入力では、全画素でコストの小さいラベル1の2枚目の画像と出力を比較する。
- 複数チャネルの非正方形画像を用い、画素座標とチャネルの対応、出力の型・shape・値域、入力画像の保持を確認する。
- 呼び出し先のアルゴリズムテストは各関数の専用テストで行う。下記の領域ごとに異なる画像を選ぶ鮮明領域選択の精度検証は別途必要であり、小規模な接続テストや単一ラベルの既知出力の合格で代替しない。

### 個別テスト

- 行数・列数がともに4以下の小さな焦点スタックを使用する。
- 最適化後のラベルに対応する画像から、全チャネルの画素が正しく取得されることを確認する。
- `calcDataCost`と`determineLabelsByAlphaExpansion`の個別テストは、それぞれの仕様書に従って実行する。

### 統合テスト

- 一部の領域だけが鮮明な位置の異なる複数画像を入力し、実際の`initAIFImage`を実行する。
- 鮮明な領域を各画像から選択して構成した既知のAIF画像と戻り値を比較する。
- 戻り値が`np.ndarray`、shape `(C, H, W)`、浮動小数点型であることを確認する。
- 戻り値が空でなく、全画素値が0以上255以下であることを確認する。

### 異常系テスト

- `None`を入力し、`TypeError: focalStackにNoneは指定できません`が発生することを確認する。
- `FocalStack`以外の代表的な不適切な型を1種類入力し、`TypeError: focalStackはFocalStack型である必要があります`が発生することを確認する。
- 焦点スタックが空の場合に、`ValueError: 焦点スタックには1枚以上の画像が必要です`が発生することを確認する。
- `focalStack.img`が4次元でない場合に、`ValueError: focalStack.imgは(K, C, H, W)の形状である必要があります`が発生することを確認する。
- Kは1以上で、C、H、Wのいずれかが0の場合に、`ValueError: 画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります`が発生することを確認する。
- 画素値が0未満または255を超える場合に、`ValueError: 画像の画素値は0以上255以下である必要があります`が発生することを確認する。

### 処理フロー目視チェックリスト

型、shape、値域、具体的な出力値および例外は自動テストで検証し、このチェックリストには含めない。

- [ ] `calcDataCost(focalStack)`の呼び出しが処理フローから欠けていない。
- [ ] `calcDataCost`の戻り値を`dataCost`として受け取っている。
- [ ] `calcDataCost`の完了後に`determineLabelsByAlphaExpansion(dataCost, smoothnessWeight)`を呼び出している。
- [ ] `determineLabelsByAlphaExpansion`の戻り値を`labelMap`として受け取っている。
- [ ] shape `(C, H, W)`の`initialAIFImage`を作成している。
- [ ] `labelMap[y, x]`のラベルを焦点スタックの画像インデックスとして使用している。
- [ ] 各画素座標`(y, x)`について、選択した画像の同じ座標から全チャネルを取得している。
- [ ] 取得した全チャネルの画素値を`initialAIFImage[:, y, x]`へ格納している。
- [ ] 初期AIF画像をshape `(C, H, W)`で返している。

## 参考資料

- Holly Jackson, Caleb Adams, Ignacio Lopez-Francos, Benjamin Recht, “Depth from Defocus via Direct Optimization,” 3.2節 Initialization。
- Supasorn Suwajanakorn, Carlos Hernandez, Steven M. Seitz, “Depth from Focus with Your Mobile Phone,” CVPR 2015, 5節 All-in-Focus Image Stitching。
- `深度推定論文まとめ 37ad1d8c40ee801e9e7ec1ef8320a8d4.md`
