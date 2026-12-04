# _makeDepthColorImage 関数仕様書

## 目的・配置

深度マップを表示範囲に応じて8bitの色インデックスへ変換し、色対応表を反転したTURBOカラーマップで、近いほど青系・遠いほど赤系のRGB画像を作成する。[保存主関数](saveDepthFromDefocusImages.md)の数値変換を担当する補助関数であり、ファイル保存は行わない。

- 宣言: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装: `src/convertC++/modules/depthFromDefocus.cpp`。
- 名前空間: `DfD::Output`。`dfd::Output`でも参照可能。
- C++17、Eigen、OpenCV imgprocを使用する。`std::uint8_t`のため`<cstdint>`、`std::tuple`のため`<tuple>`を使用する。
- 実装段階: 詳細実装済み。専用C++テストで個別4件・異常系19件を検証済み。

## 入出力

```cpp
std::tuple<Eigen::Tensor<std::uint8_t, 3>, Eigen::MatrixXi,
           Eigen::Tensor<std::uint8_t, 3>> _makeDepthColorImage(
    const Eigen::MatrixXd& depthMap,
    double nearDepth,
    double farDepth);
```

|項目|型・shape|条件|
|---|---|---|
|`depthMap`|`const Eigen::MatrixXd&`、`(H,W)`|H・Wは1以上。全要素は有限かつ正。単位m|
|`nearDepth`|`double`|表示範囲の近端。有限かつ正、単位m|
|`farDepth`|`double`|表示範囲の遠端。有限かつnearDepthより大きい、単位m|
|第1戻り値: `depthColorImage`|`Eigen::Tensor<std::uint8_t,3>`、`(3,H,W)`|RGB順の8bitカラー画像|
|第2戻り値: `colorIndexMatrix`|`Eigen::MatrixXi`、`(H,W)`|各画素の丸め済み色インデックス。全要素が0〜255の整数|
|第3戻り値: `turboColorMap`|`Eigen::Tensor<std::uint8_t,3>`、`(3,H,W)`|処理フロー4で反転TURBOを適用した直後のBGR順の8bitカラー画像。画像配列の共通規則に従い、返却時の軸順はチャネル優先とする|

入力は変更しない。`DfDDefaults`は直接読まず、主関数が取得した範囲を引数で受け取る。

戻り値はRGBカラー画像、色インデックス行列、TURBO適用直後のBGRカラー画像の順とする。`colorIndexMatrix(y,x)`は処理フロー3で実際に計算し、`cv::applyColorMap()`へ渡した値を保持する。`turboColorMap`は同じ呼び出しで生成されたBGR画像をコピーして保持する。テスト用に後から再計算・再適用した値ではない。戻り値は内部の一時的なOpenCV画像の寿命に依存しない所有データとする。

第1・第3戻り値のチャネル対応は`depthColorImage(c,y,x) == turboColorMap(2-c,y,x)`。どちらも同じ画素位置を表す。

```cpp
const auto [depthColorImage, colorIndexMatrix, turboColorMap] =
    DfD::Output::_makeDepthColorImage(depthMap, nearDepth, farDepth);
```

## 計算と前提条件

まず深度zを`[nearDepth,farDepth]`へ制限して`zClipped`とする。各画素の色インデックスgを次式で求める。

\[
g=\operatorname{lround}\left(255\frac{farDepth-zClipped}{farDepth-nearDepth}\right)
\]

- `std::clamp()`と`std::lround()`を使用する。丸めは最も近い整数、ちょうど中間の場合は0から遠い方向。インデックスは0〜255。
- 近端以下の有効深度は255、遠端以上の有効深度は0になる。範囲外でも有限かつ正なら入力エラーにせず端の色で表示する。
- 深度0・負値・NaN・無限大は範囲外の有効深度とは区別して入力エラーとする。
- 色インデックスの計算式と返却行列は従来どおり維持する。近端のインデックスは255、遠端は0。
- 内部で0〜255を順に格納した256×1の`CV_8UC1`画像へ`cv::applyColorMap(...,cv::COLORMAP_TURBO)`を適用し、256×1のBGR色対応表を取得する。`cv::flip(...,0)`で対応表の行順を反転する。
- 反転後の対応表は`reversedLUT[g] = originalTURBO[255-g]`。深度の色インデックス画像へ`cv::applyColorMap(indexImage,bgrImage,reversedLUT)`を適用する。カラー結果はBGR順のチャネル優先Tensor`turboColorMap`へコピーして保持し、RGBへ対応させた別のTensorも作成する。
- 最終的なRGB画素値はインデックス0で`[122,4,3]`（遠端・赤系）、128で`[161,253,61]`、255で`[48,18,59]`（近端・青紫系）。中間の128は元TURBOの127番の色になる。カラー画像とインデックス行列は、どちらも深度値そのものではない。

## 処理フロー

1. 深度マップのshape・値、nearDepth・farDepthの条件を確認する。
2. H×Wの8bit単一チャネル画像と、H×Wの整数行列`colorIndexMatrix`を初期化する。
3. 深度マップの各画素を取り出し、表示範囲へ制限して色インデックスを計算し、同じ値を単一チャネル画像と`colorIndexMatrix`へ格納する。
4. TURBOの色対応表を反転して深度の色インデックス画像へ適用し、生成したBGR画像を保持する。
   - 4-1. 0〜255を順に格納した256×1の単一チャネル画像を作成する。
   - 4-2. `cv::applyColorMap()`でTURBOの256色のBGR色対応表を取得する。
   - 4-3. `cv::flip()`で色対応表の行順を反転する。
   - 4-4. `cv::applyColorMap()`へ深度の色インデックス画像と反転色対応表を渡し、BGR画像を取得する。
   - 4-5. BGR画像の各画素を`(3,H,W)`のuint8 Tensor`turboColorMap`へ格納する。
5. `(3,H,W)`のuint8 Tensorを初期化し、カラー画像の各BGR画素をRGBのチャネル順へ対応させて格納する。
6. 作成したRGB Tensor、`colorIndexMatrix`、`turboColorMap`の順で組み立てて返す。

## 例外

- 高さまたは幅が0: `std::invalid_argument`、`深度マップの高さと幅は1以上にしてください`。
- 深度に非有限値または0以下がある: `std::invalid_argument`、`深度マップは正の有限値にしてください`。
- 表示範囲が有限かつ`0 < nearDepth < farDepth`でない: `std::invalid_argument`、`表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください`。
- OpenCV画像処理例外: `std::runtime_error`、`保存用画像を生成できません`。

## テスト方法

`src/other/test/_makeDepthColorImageTest.cpp`の`main()`から全テストを実行する。実関数へ直接入力し、OpenCVや補助関数を差し替えない。最初の不合格で停止する。

- 個別テスト1: `depthMap=[[1,2,3]]`、near=1、far=3。第2戻り値を期待行列`[[255,128,0]]`と直接比較する。第1戻り値の期待RGB画像は画素順に`[[48,18,59],[161,253,61],[122,4,3]]`、第3戻り値の期待BGR画像は`[[59,18,48],[61,253,161],[3,4,122]]`。戻り値が3要素で、型・shapeがそれぞれ`(3,1,3)`、`(1,3)`、`(3,1,3)`に一致すること、全戻り値の全要素と入力不変を確認する。
- 個別テスト2: `depthMap=[[0.5,4]]`、near=1、far=3。期待インデックス行列は`[[255,0]]`、期待RGBは`[[48,18,59],[122,4,3]]`、期待BGRは`[[59,18,48],[3,4,122]]`。表示範囲外の正の深度が両端のインデックス・色になることを確認する。
- 個別テスト3: 2×2の深度`[[1,3],[3,1]]`、near=1、far=3。期待インデックス行列は`[[255,0],[0,255]]`。全戻り値について上下左右の画素位置を全要素比較し、第1・第3戻り値のRGB/BGRチャネル対応も確認する。
- 個別テスト4: `depthMap=[[1.5,2,2.5]]`、near=1、far=3。丸め前は`[[191.25,127.5,63.75]]`となるため、第2戻り値を`[[191,128,64]]`と完全一致で比較する。小数部の切り下げ・ちょうど0.5の切り上げ・0.5超の切り上げを確認する。RGBの固定期待値は`[[40,188,235],[161,253,61],[251,129,34]]`。
- 異常系テスト: 高さ0・幅0、深度0・負値・NaN・正負の無限大、nearまたはfarの0・負値・非有限値、near=far・near>farを1項目ずつ不正にしたケースで例外型・メッセージを確認する。
- OpenCVの内部エラーを実入力で再現できない場合は未検証と明記し、差し替えで再現しない。

整数画像・インデックス行列の比較は完全一致。全正常系で3要素の戻り値の型・shapeを確認し、色インデックス行列の全要素の0〜255と、第1・第3戻り値のRGB/BGRチャネル対応を確認する。期待行列は固定値として記述し、テスト内で対象の変換式を再実装して期待値を生成しない。結果ファイルは`data/test_results/_makeDepthColorImage/`に共通規則で保存する。統合テストは主関数側で実施する。

## 目視チェックリスト

- [x] 入力チェックの後に単一チャネル画像と色インデックス行列を初期化している。
- [x] 深度の範囲制限、インデックス算出、カラーマップ適用の順になっている。
- [x] 同じ計算結果をカラーマップ用の単一チャネル画像と色インデックス行列へ格納し、返却のための再計算を行っていない。
- [x] TURBO色対応表を反転してから深度のインデックス画像へ適用し、そのBGR結果をチャネル優先Tensorへ格納している。返却用の再適用を行っていない。
- [x] OpenCVのBGR結果をRGBのチャネル優先Tensorへ格納している。
- [x] 保存処理やDfDDefaultsの読み取りを含めず、RGB Tensor・色インデックス行列・BGR Tensorの順に返している。

## 検証状況

- 今回の事前確認: 旧仕様の処理順は6項目とも達成していたが、近端が赤系・遠端が青系で新要件と不一致。色対応表反転を含む新チェックでは5項目達成・1項目未達。
- 今回の完了確認: 色インデックス計算・返却値を維持し、処理フロー4-1〜4-5で色対応表の生成・反転・適用を実装。新仕様の目視チェック6/6項目達成。
- C++構文チェック、既存VS Codeタスクに基づくビルドに成功。OpenCV 4.9で個別4/4件・異常系19/19件、全23件合格。RGB/BGRの既知値も対象C++環境で確認済み。
- OpenCVの内部例外を実入力で再現する検証は未実施。該当時の日本語runtime_error変換は実装済みだが、テストの合格数には含めない。
- 保存主関数の39件も反転後の固定期待値で合格。色変換23件と合わせて全62件合格。実深度推定からPNG保存までの統合1件を含む。
