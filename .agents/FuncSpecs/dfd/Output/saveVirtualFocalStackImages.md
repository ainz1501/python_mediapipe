# saveVirtualFocalStackImages 関数仕様書

## 目的・配置

真値のAIF画像、深度マップ、光学パラメータから焦点スタックを生成し、指定した親ディレクトリ内の新しいサブディレクトリへJPG画像とparams.jsonを保存する。返却した保存先を入力として `evaluateDepthFromDefocusAccuracy.cpp` を実行できるテストデータを作る。

- 新関数の公開名: `DfD::Output::saveVirtualFocalStackImages()`。
- 宣言先: `src/convertC++/include/depthFromDefocus.hpp`。
- 実装先: `src/convertC++/modules/depthFromDefocus.cpp`。
- 使用言語: C++17。Eigen、OpenCV、標準filesystemを使用する。
- 仕様書作成のみ。新関数とテストコードは未実装。
- 生成には既存の `DfD::Input::makeVirtualFocalStackImages()` を使用し、ぼかし計算を重複実装しない。

## 入出力

```cpp
std::string
saveVirtualFocalStackImages(const Eigen::Tensor<double, 3>& trueAIFImage, const Eigen::MatrixXd& trueDepthMap, double focalLength, const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize, const std::string& directoryPath);
```

|引数名|型・shape|単位・条件|説明|
|---|---|---|---|
|`trueAIFImage`|`const Eigen::Tensor<double, 3>&`、`(3,H,W)`|RGB、有限かつ0〜255|真値の全焦点画像|
|`trueDepthMap`|`const Eigen::MatrixXd&`、`(H,W)`|m、有限かつ正|各出力画素の真値深度|
|`focalLength`|`double`|m、有限かつ正|全画像共通の焦点距離|
|`focusDistance`|`const Eigen::VectorXd&`、K要素|m、有限かつ全要素がfocalLengthより大きい|生成する画像ごとの合焦距離。入力順を保存番号へ対応させる|
|`apertureDiameter`|`double`|m、有限かつ正|全画像共通のレンズ開口径|
|`pixelSize`|`double`|m/pixel、有限かつ正|全画像共通の画素幅|
|`directoryPath`|`const std::string&`|空でない`data/`配下のパス|保存先の親ディレクトリ。相対パスは作業ディレクトリ基準|
|`savedDirectoryPath`|戻り値`std::string`|-|全ファイルの保存に成功した新しいサブディレクトリのパス。失敗時は返却せず例外を送出する|

H・W・Kは1以上。AIF画像と深度マップの高さ・幅は一致する。入力は変更しない。合焦距離の並べ替え、画像のリサイズ・正規化、ノイズ・露出変化・幾何変換は追加しない。

## 設定値

|設定|指定内容|
|---|---|
|局所カーネルサイズ|呼び出し開始時の`DfD::DfDDefaults::maxKernelSize`。既存初期値17。1以上の奇数|
|最小ボケ半径閾値|既存生成関数が使用する`DfD::DfDDefaults::minBlurRadius`。既存初期値2。0以上|
|JPEG品質|ユーザー指定により85（Googleのおすすめ）。`cv::IMWRITE_JPEG_QUALITY`へ明示する|
|8bit変換|ユーザー指定により小数部を切り捨てる。四捨五入しない|

既存の公開設定を上書きせず、生成と推定で使用した設定をテスト時に明記する。既存生成関数は閾値を引数に持たないため、その内部呼び出しは現在の公開設定を使う。同時実行中の設定変更は本仕様の対象外。

## 保存結果

引数の親ディレクトリがなければ親も含めて作成し、既存の親ディレクトリも使用できる。ユーザー指定により、呼び出しごとに新しいサブディレクトリを作成し、その直下へ保存する。

- サブディレクトリ名は `focalStack_0001`、`focalStack_0002`、…とする。1から検索して未使用の最小番号を選び、最低4桁でゼロ埋めする。10000以降も桁を切り詰めない。
- ファイル・ディレクトリ・シンボリックリンクを含め、同名エントリがあれば使用済みとする。リンク先が存在しないリンクも再利用しない。
- 既存サブディレクトリの中身には触れず、古いJPG・params.jsonの削除・上書き・追記はしない。親ディレクトリ直下の既存JPGも新しいデータセットへ混ぜない。
- 同じ親ディレクトリへの並列呼び出しの排他制御は今回の範囲外。新規サブディレクトリの作成に失敗した場合は、既存ディレクトリへフォールバックせず中止する。

|保存名|内容|
|---|---|
|`IMG_0001.jpg`〜画像番号KのJPG|RGBの生成画像をJPEGとして保存。各画像はH×W・8bit・3チャネル|
|`params.json`|focalLength、focusDistance、apertureDiameter、pixelSizeの4キーを持つJSONオブジェクト|

- 画像番号は1から始まる。focusDistance(k)はIMG番号k+1に対応する。
- 画像番号の桁幅は `max(4, Kの十進桁数)` とし、同じデータセットの全画像で揃える。Kが9999以下なら4桁、Kが10000なら `IMG_00001.jpg`〜`IMG_10000.jpg` とする。これにより辞書順と画像順を一致させ、枚数の独自上限は設けない。
- JSONのfocusDistanceはK要素の数値配列とし、入力順と長さ・単位を保持する。単一パラメータは数値として保存する。画像枚数や寸法をこの4キーへ混在させない。
- JSONではdouble値を意図的に丸めず、読み戻しで同じdouble値を復元できる数値精度で記述する。具体的なJSON書き出し手段は実装時に既存依存の範囲で選び、読み込み関数との往復を検証する。
- 真値AIF画像・真値深度マップの追加ファイル保存は今回の出力に含めない。数値精度テストは、呼び出し側が保持する元の真値と比較する。
- 返却パスは `directoryPath / 選択したサブディレクトリ名` を表す。相対入力の場合は相対パスのままでよい。評価プログラムの `directoryPath` には、この返却パスを指定する。親ディレクトリだけを指定すると直下に画像がないため、読み込み先として使用しない。

## 使用関数の呼び出し

### DfD::Input::makeVirtualFocalStackImages()

仕様書: [makeVirtualFocalStackImages.md](../Input/makeVirtualFocalStackImages.md)

```cpp
const auto [imgs, K, C, H, W] = DfD::Input::makeVirtualFocalStackImages(trueAIFImage, trueDepthMap, focalLength, focusDistance, apertureDiameter, pixelSize, kernelSize);
```

|入力・出力|型・shape|概要|
|---|---|---|
|真値画像・真値深度・光学値|本関数の同名引数と同じ|入力を変更せず、そのまま渡す|
|`kernelSize`|`int`|取得した局所カーネルサイズ|
|`imgs`|`Eigen::Tensor<double,4>`、`(K,3,H,W)`|JPEG化前の生成焦点スタック。有限のdouble画素値、0〜255|
|`K,C,H,W`|各`Eigen::Index`|画像枚数、チャネル数、高さ、幅|

ぼかしの式・境界処理・画素計算は生成関数側の仕様へ分離する。全体カーネル行列`(KHW,HW)`は作成しない。

### 画像・パラメータ保存

- 各画像の `(3,H,W)` を画素座標で取り出し、内部の `cv::Mat(CV_8UC3)` へ `[B,G,R]` の順で切り捨てたuint8値を格納する。Eigen TensorのメモリをHWC画像として直接ラップしない。
- `cv::imwrite()` に品質100を渡してJPG保存し、戻り値を確認する。
- JSONの書式は [loadOpticalParametersFromDirectory.md](../Input/loadOpticalParametersFromDirectory.md) の読み込み契約に合わせる。
- 画像名・RGB・画像順は [loadImagesFromDirectory.md](../Input/loadImagesFromDirectory.md) の読み込み契約に合わせる。

## 処理フロー

1. 入力と既存公開設定を取得し、型付き引数で表現されないshape・要素数・値域・保存先条件を確認する。
2. `DfD::Input::makeVirtualFocalStackImages()`を呼び出し、imgs・K・C・H・Wの順で取得する。
3. 生成結果のshape・有限性・値域を確認する。
4. `std::filesystem::create_directories()`で親ディレクトリを用意する。
5. 連番で未使用のサブディレクトリ名を探し、`std::filesystem::create_directory()`で新規作成する。その内部の画像名・params.jsonの保存先パスを作成する。
6. for文で画像番号kを取り出し、imgsの各チャネル・各画素を保存用BGR画像へ切り捨て変換する。
7. `cv::imwrite()`で番号k+1のJPGを品質100で保存し、保存成功を確認してから次の画像へ進む。
8. 全画像の保存後、同じ光学値と合焦距離順をparams.jsonへ保存し、書き込み成功を確認する。
9. 全出力の保存に成功したらsavedDirectoryPathを返す。

失敗時は例外を送出して後続画像・JSON保存へ進まない。途中まで保存したファイルの巻き戻しや既存ファイルの復元は保証しない。失敗したディレクトリを完成したテスト入力として扱わない。

## 前提条件・例外

- shape・要素数・数値条件・空の保存先の違反は `std::invalid_argument` と日本語メッセージで拒否し、ディレクトリ作成・書き込みより前に検出する。
- 深度の0以下・非有限値、光学値の非有限値・非正値、focusDistanceとfocalLengthの大小関係、Kの正値、カーネルサイズ・閾値の条件をそれぞれ確認する。
- 元の真値深度は正であれば生成に使える。推定関数の探索範囲内にあるかは、評価用入力を決める呼び出し側が確認する。生成側で探索範囲へクリップしない。
- 保存先状態の取得・ディレクトリ作成・JPEG保存・JSON保存に失敗した場合は `std::runtime_error` と日本語メッセージを送出する。`cv::imwrite()`のfalseも失敗とする。
- OpenCVの保存・変換例外は日本語の `std::runtime_error` へ変換する。例外メッセージは下表の形式とする。
- C++であるためPythonのNoneや異なる引数型を渡す実行時テストは対象外。

|条件|例外・日本語メッセージ|
|---|---|
|AIFのチャネル数違反、H・Wが0|`std::invalid_argument`: 真値AIF画像は高さ・幅が1以上の3チャネル画像にしてください|
|深度の寸法不一致|`std::invalid_argument`: 真値深度マップとAIF画像の高さ・幅が一致しません|
|AIFの非有限値・値域違反|`std::invalid_argument`: 真値AIF画像は0以上255以下の有限値にしてください|
|深度の非有限値・非正値|`std::invalid_argument`: 真値深度マップは正の有限値にしてください|
|focalLength・apertureDiameter・pixelSizeの条件違反|`std::invalid_argument`: 光学パラメータは正の有限値にしてください: パラメータ名|
|Kが0、合焦距離の条件違反|`std::invalid_argument`: 合焦距離は1要素以上で全要素を焦点距離より大きい有限値にしてください|
|カーネルサイズ違反|`std::invalid_argument`: カーネルサイズは1以上の奇数にしてください|
|最小ボケ半径閾値違反|`std::invalid_argument`: 最小ボケ半径閾値は0以上にしてください|
|空の保存先|`std::invalid_argument`: 保存先の親ディレクトリは空にできません|
|生成結果のshape・有限性・値域違反|`std::runtime_error`: 生成した焦点スタックの形式または画素値が不正です|
|保存先状態の取得・ディレクトリ作成失敗|`std::runtime_error`: 焦点スタックの保存ディレクトリを使用できません: パス|
|OpenCV内部画像への変換失敗|`std::runtime_error`: 焦点スタックの保存用画像を生成できません|
|JPEG保存失敗|`std::runtime_error`: 焦点スタック画像を保存できません: ファイルパス|
|JSON書き込み・クローズ失敗|`std::runtime_error`: 光学パラメータを保存できません: ファイルパス|

## テスト方法

テスト先: `src/other/test/saveVirtualFocalStackImagesTest.cpp`。実関数と実生成関数を直接使用し、差し替えない。既存の実写ディレクトリは使わず、`data/test_inputs/saveVirtualFocalStackImages/`配下の専用一時ディレクトリを使用する。

### 個別テスト

- 既知入力は高さ・幅とも4以下とし、非正方形画像、チャネル・画素ごとに異なる値、0・255、小数値を含める。
- 生成の既知計算は生成関数の専用テストでJPEG化前のdouble値を比較する。比較はrtol=0、atol=1e-4で、事前に丸めない。
- 保存主関数には同じ既知入力を渡し、JPGの枚数、番号順、H×W・8bit・3チャネル、RGB/BGR対応、小数切り捨て、品質設定、入力不変を確認する。
- JPEGは非可逆圧縮である。品質100でも、読み戻した値と元の真値・生成double値の完全一致やatol=1e-4を要求しない。保存形式の比較では、独立に記述した既知の正しい8bit BGR配列を同一環境・同一品質でJPEG化した参照結果との一致を確認する。ぼかし計算や保存対象関数を模倣して期待画像を作らない。
- params.jsonを実読み込み関数へ渡し、4値とfocusDistanceの順序・要素数が入力に対応することを確認する。パラメータには意図的な丸めや単位変換がないことを確認する。
- 同じ親ディレクトリへ2回呼び出し、別のサブディレクトリとその内部のJPG・JSONが作られ、最初のデータセットの内容が変化しないことを確認する。
- 親直下にJPGやparams.jsonがあっても変更しないことを確認する。focalStack_0001が既存ファイル・ディレクトリ・リンク切れリンクの場合も避け、未使用番号を選ぶことを確認する。
- 返却したsavedDirectoryPathが実際の保存先と一致し、その直下だけで画像K枚と対応するparams.jsonを読み込めることを確認する。

### 統合テスト

- 返却したsavedDirectoryPathを実画像読み込み関数と実光学値読み込み関数へ渡し、ファイル順と合焦距離順が対応し、そのまま実FocalStackを作成できることを確認する。
- 評価プログラムの指定入力先にテスト専用データを用意して実行し、実推定・AIFと深度カラー画像の保存・正常終了を確認する。既存入力は変更しない。
- 真値深度・真値AIFとの推定精度比較は、JPEG圧縮誤差、有限カーネル、最適化条件、深度の識別可能性に影響される。許容誤差・評価指標は未指定のため、単に実行が成功したことを精度合格としない。
- 生成と推定に同じぼかしモデルを用いるため、このテストは合成データ上の整合性確認である。実写画像の物理的再現性や推定精度の保証とは区別する。

### 異常系テスト

- 空の画像軸、チャネル数違反、画像・深度の寸法不一致、画像値の下限・上限・非有限、深度の非正・非有限、光学値の条件違反、空の合焦距離、サイズ・閾値の条件違反を1項目ずつ確認する。
- 空の保存先、保存先が通常ファイル、実書き込み権限エラー、JPEG・JSON保存失敗を実環境で再現できる範囲で確認する。再現できない失敗は未検証とし、モックで通過させない。
- 検証可能な既存名の衝突は別サブディレクトリへ回避する正常系とし、異常終了と混同しない。途中失敗後も既存データセットが保持され、完成パスを返さないことを確認する。

## 処理フロー目視チェックリスト

- [ ] 入力・保存先の事前確認後に生成関数を呼び出している。
- [ ] 生成関数へ真値・光学値・設定を仕様の引数順で渡し、5戻り値を順に受け取る。
- [ ] 画像番号kとfocusDistance(k)を対応させ、RGBからBGRへの対応と切り捨てを保存前に行う。
- [ ] 新規サブディレクトリを選んで作成し、既存データセットへ書き込まない。
- [ ] 各JPGの保存成功を確認してから次の画像へ進み、全画像の後にJSONを保存し、完了したサブディレクトリのパスを返す。
- [ ] 例外時に後続処理を実行せず、既存入力や真値を変更しない。

## 未確定事項・確認状況

- 確定: JPGとparams.jsonを同じ新規サブディレクトリへ保存する。指定する親ディレクトリは既存のものも使用可能。JPEG品質100、小数部切り捨て。以上はユーザー回答に基づく。
- 生成・保存の入出力に関する確認待ちの必須事項はない。JSONの書き出し手段は実装時の選択とし、形式・数値精度・読み込み互換性は上記契約を満たす。
- 新しい関数名・配置・既存生成関数の再利用・ファイルとサブディレクトリの命名・保存先パスの返却は、既存モジュールと評価側の形式に合わせた本仕様の設計。コードは変更していない。
- 未検証: 本仕様の実装・テスト、実行時間、実画像相当の解像度での生成、推定精度。局所カーネル方式でも生成時間と焦点スタックの保持メモリは画像枚数・寸法に依存する。
