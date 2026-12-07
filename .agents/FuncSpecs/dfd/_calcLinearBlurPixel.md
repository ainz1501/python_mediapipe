# _calcLinearBlurPixel 関数

## 目的・配置

行優先で平坦化した1チャネルの画像ベクトルと局所カーネルから、指定座標(x,y)の積和を返す。負値・255超過を保持し、線形性を壊すクリッピングを行わない。

- 公開名: `DfD::_calcLinearBlurPixel()`。applyA()の内部補助関数。
- 宣言: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- 使用言語: C++17、Eigen。関数と専用テストを実装済み。
- 親仕様: [applyA.md](applyA.md)。既存`_calcBlurPixel()`の変更ではなく、別の補助関数として定義する。

## 入出力

```cpp
double
_calcLinearBlurPixel(const Eigen::VectorXd& inputVector, const Eigen::MatrixXd& blurKernel, Eigen::Index H, Eigen::Index W, Eigen::Index x, Eigen::Index y);
```

|引数名|型・shape|内容|
|---|---|---|
|inputVector|const Eigen::VectorXd&、HW要素|有限の符号付きdouble値。要素yW+xが画像の(y,x)に対応|
|blurKernel|const Eigen::MatrixXd&、S×S|正の奇数S、有限・非負・総和1の局所カーネル|
|H・W|Eigen::Index|1以上、inputVectorの画像としての高さ・幅|
|x・y|Eigen::Index|対象座標。0以上W未満、0以上H未満。引数順はx・y|
|blurPixel|戻り値double|対象画素の積和結果。範囲制限・丸め・クリッピングなし|

入力のshape・要素数・値域などは既存C++数値関数と同様に呼び出し側が保証する。カーネルの検証や再正規化はこの関数では行わない。入力を変更せず、共有の出力・作業領域へ書き込まない。

## 処理フロー

1. blurPixelを0で初期化し、r=blurKernel.rows()/2を取得する。
2. for文で相対座標v・uを-rからrまで取り出す。
3. 参照座標refY=y+v、refX=x+uを取得する。
4. 参照座標が範囲内なら、blurKernel(v+r,u+r)とinputVector(refY*W+refX)の積をblurPixelへ加算する。範囲外なら画素値0との積として扱い、配列を参照しない。
5. 全積和の完了後、blurPixelをそのまま返す。

画像へ実際の0パディングを追加しない。カーネルは反転せず、境界で残った重みの総和による再正規化も行わない。inputVectorをTensorや画像配列へコピーしない。

## 計算式

```text
pixel(refY,refX) = inputVector(refY*W+refX)  （画像内）
                  0                        （画像外）

blurPixel = Σv=-r..r Σu=-r..r
            blurKernel(v+r,u+r) * pixel(y+v,x+u)
```

本関数内でカーネル生成や並列ループは行わない。画素間の並列化は親のapplyA()が受け持つ。非有限の演算結果は親関数で検出する。

## テスト方法

テスト先: `src/other/test/_calcLinearBlurPixelTest.cpp`。実関数を直接呼び出し、行・列4以下の既知入力を使用する。入力・実行コード・期待値・実出力・合否を日本語表示し、最初の不合格で止める。

- 個別1: H=W=2、inputVector=[-1,2,-3,4]、カーネル `[[1,2,1],[2,4,2],[1,2,1]]/16`。座標(0,0)、(1,0)、(0,1)、(1,1)で、それぞれ `-0.125、0.6875、-0.25、0.8125`を期待する。
- 個別2: H=W=1、inputVector=[300]、カーネル[[1]]、座標(0,0)で300。inputVector=[-5]なら-5。255超過と負値の保持を確認する。
- 個別3: H=W=1、inputVector=[9]、3×3の全要素1/9カーネル、座標(0,0)で1。画像外0と境界での再正規化なしを確認する。
- 個別4: H=W=2、inputVector=[-1,2,-3,4]、カーネル `[[0,0,0],[0,0,1],[0,0,0]]`。座標(0,0)で2、(1,0)で0。カーネル非反転と範囲外の安全な扱いを確認する。
- 個別5: H=1・W=3、inputVector=[11,22,33]と中心1のカーネルで、座標(2,0)の期待値33を確認する。H=3・W=1の同じベクトルなら座標(0,2)で33。非正方形の座標対応を、ベクトルの行・列とも4以下で確認する。
- 全ケースでdouble型、有限性、期待値との一致、入力ベクトル・カーネルの保持を確認する。数値比較はrtol=0、atol=1e-4とし、比較前に丸めない。
- 統合テストは実カーネル生成と組み合わせてapplyA()の専用テストで行う。仮置き・モックへ置換しない。
- 不正入力を拒否するテストは、入力チェックを省略するC++方針上の対象外。巨大値による計算異常は親側の例外伝播で扱う。

## 処理フロー目視チェックリスト

- [x] 集計値と相対座標の変数を呼び出しごとのローカルとして保持する。
- [x] 範囲内判定後にrefY*W+refXを参照し、カーネルの同じ相対位置と掛ける。
- [x] カーネルを反転せず、全ての積を加算してから結果を返す。
- [x] 画像コピー・実際のパディング・再正規化・クリッピング・共有領域への書き込みを追加しない。

## 検証状況

C++関数の宣言・定義と専用テストを実装し、個別5ケースが合格した。double型・有限性・既知値との一致（rtol=0、atol=1e-4）・入力保持を実関数で確認した。事前の目視4項目は未実装だったが、実装後に全項目を確認した。applyA()は未実装のため、実カーネル生成と組み合わせる親側の統合テストは未検証として、その実装後に専用テストで行う。applyAT()への流用やその契約変更は今回の対象外。
