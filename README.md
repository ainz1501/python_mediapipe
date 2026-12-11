# 更新履歴

## v13.0.0（2026-12-09）

- `v12.1.0`以降のコミット済みコード（2026-12-06〜2026-12-09、最終コミット`bf9c7f0`）を反映。新規評価コード・専用テストの追加に伴い、メジャーバージョンを更新。

### `src/convertC++/include/depthFromDefocus.hpp`

- `_calcLinearBlurPixel`の宣言を追加。
- `_optimizeDepthMap`を5要素tupleへ変更し、画素ごとの黄金分割探索反復回数を第5戻り値`iterationMat(H, W)`へ追加。`_alternatingMinimization`の第6戻り値と`depthFromDefocus`の第3戻り値にも反復回数マップを追加。

### `src/convertC++/modules/depthFromDefocus.cpp`

- `_optimizeDepthMap`を`cv::parallel_for_`による画素単位の並列探索へ変更。画素番号から座標を復元し、探索区間を画素ごとのローカル変数で保持して、担当する深度と反復回数の要素へ書き込む。
- 最後の画素だけが返却用の探索区間・MSEを保存する構成とし、高さ・幅が正で画素数が`int`上限以下であることを、積の計算前に検証する入力チェックを追加。
- `_alternatingMinimization`から最終周回の反復回数マップを返し、`depthFromDefocus`へ引き継ぐ。黄金分割探索ごとの進捗表示を削除し、初期化・深度更新・AIF更新・最終MSEの表示を追加。
- `_calcLinearBlurPixel`を実装。行優先の1チャネルベクトルと局所カーネルから指定座標の積和を返す。画像外を0とし、カーネル反転・境界再正規化・クリッピングを行わず、負値や255を超える結果も保持する。
- 行列フリー方式は移行途中で未完成。今回のコミット済み実装では、全体カーネル行列・Gram行列を使う既存の最適化処理を保持しており、`applyA`との統合は未実装。

### `src/convertC++/dfd_cpp.pyi`

- Python型スタブの`_optimizeDepthMap`を5要素、`_alternatingMinimization`を6要素tupleへ更新し、反復回数マップの型を追加。

### `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`

- C++版`depthFromDefocus`の3出力を受け取るよう変更し、読み込み・推定完了の進捗表示を追加。保存処理には従来どおり深度マップとAIF画像を渡す。

### `src/convertC++/evavluteDepthFromDefocusAccuracybyVirtualParams.cpp`

- 既知AIF・深度・光学値から仮想焦点スタックを生成し、推定深度とチャネル別AIFを表示する評価コードを追加。
- コミット済みコードでは`depthFromDefocus`の受け取りが旧2出力のままで、現行C++宣言の3出力との整合は未完成。

### `src/convertC++/test.cpp`

- 線形積和の確認段階では、3×3画像の左上画素を1チャネル・2チャネルで計算して表示。最終版は仮想画像の生成・保存デモへ変更。
- 深度が上・中・下で1m・2m・3mとなる9×9画像、RGB市松模様のAIF、合焦距離1・1.5・2・2.5・3mから、9×9カーネルを使って焦点スタック5枚を生成。最終版のAIF成分は240または25。
- `data/outputs/test_outputs/`へ`trueAIFImage.png`、`focalStack_0001.png`〜`focalStack_0005.png`を保存。RGB・チャネル優先配列からOpenCVのBGR画像へコピーして出力する。
- ぼけなし・弱・強の3カーネルを、可視化用コピーだけ最大値255へ揃えてグレースケールPNGへ保存。真値深度も既存の色変換関数でカラー化し、`trueDepthMap.png`へ保存する。

### `src/evaluation/evaluateDepthFromDefocusAccuracybyFocalStackNum.py`

- C++拡張の配置先をモジュール検索パスへ追加し、`dfd_cpp`のimportを追加。既存の評価処理は引き続きPython版を呼び出すため、C++版への切り替えは未実施。

### `src/other/test.py`

- C++拡張を`dfd`という別名でimportするよう変更し、Gaussian重みを直接計算・表示する実行処理を削除。

### `src/other/test/_calcLinearBlurPixelTest.cpp`

- 符号付き入力、クリッピングなしの結果、画像境界、カーネル非反転、非正方形の座標対応と入力保持を確認する専用テストを追加。

### `src/other/test/optimizeDepthMapTest.cpp`

- 5戻り値に合わせ、反復回数マップの形状・固定期待値と、縦長入力・画素ごとの停止条件の違いを確認するテストを追加。

### `src/other/test/optimizeDepthMapParallelTest.cpp`

- 実逐次版と1スレッド・4スレッドの並列版について、全5出力の一致と小規模入力での実行性能を確認するテストを追加。

### `src/other/test/optimizeDepthMapBindingsTest.py`

- Pythonから並列探索の5出力・座標対応・反復回数マップ・入力保持を確認する専用テストを追加。

### `src/other/test/alternatingMinimizationTest.cpp`

- 追加された第6戻り値の反復回数マップを、深度・画像・内部行列・MSEと合わせて検証するよう更新。

### `src/other/test/dfdBindingsTest.py`

- `_optimizeDepthMap`と`_alternatingMinimization`の期待出力へ反復回数マップを追加。

### 動作確認

- 並列探索の保存済み記録では、当時の作業ツリー関連81/81件とコミット対象版のバインディング31/31件が合格。主要C++15件もコミット候補で再確認。実逐次版との5出力一致、実4スレッドの使用を確認し、小規模測定では約2.84倍の速度を記録した。入力・環境に依存する測定であり、実写サイズの性能は未検証。証跡は`data/test_results/optimizeDepthMap/v12.1.0_c4f8017_20261206_213744.txt`と`data/test_results/alternatingMinimization/v12.1.0_c4f8017_20261206_213744.txt`。両ファイルの同じ結果は重複集計しない。
- 線形積和は構文確認・ビルドと個別5/5件が合格。2チャネル表示確認時は専用5件と表示1件の6/6件が合格。証跡は`data/test_results/_calcLinearBlurPixel/v12.1.0_2454b6d_20261207_151502.txt`と`data/test_results/_calcLinearBlurPixel/v12.1.0_66f3abc_20261208_184718.txt`。親`applyA`との統合は未検証。
- カーネルPNG保存は専用16件と保存確認3件の19/19件、真値深度PNG保存は専用23件と保存確認1件の24/24件が合格。型・寸法・保存全画素の固定期待値との一致を確認し、真値深度保存時には既存PNGのハッシュ保持も確認。証跡は`data/test_results/blurKernelGrayscale/v12.1.0_1048ad5_20261209_135657.txt`と`data/test_results/virtualTrueDepthMap/v12.1.0_bf9c7f0_20261209_225556.txt`。
- 上記は各コミット・実行条件に対応する保存済み結果。今回のREADME更新ではC++・Pythonテストを再実行していない。関連する重複ケースは合算せず、現在の未コミット変更の合格とは扱わない。
- 未検証: 実写サイズの速度・深度精度、仮想生成の物理的妥当性・復元精度、巨大Tensorによる画素数上限超過、再現不能なOpenCV内部例外。現在の未コミットの画像リサイズ読み込み処理と生成物変更は本項に含めていない。

## v12.1.0（2026-12-06）

- `v12.0.0`以降のコミット済みコード（`c3ccd18`・`c30bc69`）を反映。既存ファイル内の戻り値追加と比較デモの変更に伴い、マイナーバージョンを更新。

### `src/convertC++/include/depthFromDefocus.hpp`

- `DfD::_goldenSectionSearch`の戻り値を9要素tupleへ変更し、末尾に`int`型の反復回数`iterationCount`を追加。従来の8要素の順序は維持。

### `src/convertC++/modules/depthFromDefocus.cpp`

- `DfD::_goldenSectionSearch`の終了時に、完了した反復回数を第9戻り値として返すよう変更。深度・区間・MSEの計算と停止条件の変更なし。

### `src/convertC++/dfd_cpp.pyi`

- `_goldenSectionSearch`のPython型スタブを、末尾に`int`を持つ9要素tupleへ更新。既存の関数ポインタ登録を通じてPython側にも追加戻り値を公開。

### `src/other/test/goldenSectionSearchTest.cpp`

- tupleの要素数と第9要素の型を確認し、MSE閾値による停止・反復上限による停止の反復回数を固定期待値と比較するテストを追加。

### `src/other/test/dfdBindingsTest.py`

- 黄金分割探索の検証を9要素tupleへ更新し、従来のMSE2値に加えて、追加要素が`int`型で期待反復回数1であることを確認。

### `src/convertC++/test.cpp`

- 画像保存の確認デモを、実焦点スタック画像1枚のリサイズ比較へ変更。`cv::resize`の面積補間`INTER_AREA`を使い、幅640・高さ480へ縮小。
- 元画像と縮小画像を実寸のまま左右へ並べ、画像サイズの注記を付けた`comparison.png`と、縮小画像`resized_640x480.png`を`data/outputs/resizeComparison/`へ保存。

### 動作確認

- 保存済み記録では、黄金分割探索12/12件・候補深度MSE10/10件・深度最適化6/6件・Pythonバインディング31/31件の計59/59件が合格（個別43、統合13、異常系3）。構文確認・ビルド・更新した拡張モジュールのimportも成功。証跡は`data/test_results/goldenSectionSearch/v12.0.0_c3ccd18_20261205_191702.txt`。
- リサイズ比較では、構文確認・ビルド・実行と統合テスト1/1件が合格。640×480・8bit3チャネル、比較画像の左右全画素と各元画像の完全一致、入力画像のSHA-256保持を確認し、比較PNGを目視確認。証跡は`data/test_results/resizeComparisonCpp/v12.0.0_c30bc69_20261206_183129.txt`。
- これらは各コミット・実行条件に対応する過去の結果。今回のREADME更新ではC++・Pythonテストを再実行していない。OpenCVの補間アルゴリズム自体の精度、GUIウィンドウ表示、実画像の深度推定精度は未検証。
- 現在作業中の画素単位の並列化、仕様書の移動、その他の未コミット変更は本項に含めていない。

## v12.0.0（2026-12-05）

### `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`

- 読み込んだ画像群・光学パラメータで`DfD::FocalStack`を作成し、`DfD::depthFromDefocus()`の深度・AIF画像を`DfD::Output::saveDepthFromDefocusImages()`へ渡す処理を実装。
- 入出力先はファイル内で指定し、引数なしで実行する。指定先へAIF・深度TURBOカラーのPNG2枚を連番保存し、保存成功後に正常終了する。例外時は日本語メッセージと終了コード1を返す。

### `src/other/test/evaluateDepthFromDefocusAccuracyTest.cpp`・`src/other/test/evaluateDepthFromDefocusAccuracyTest.py`

- 実クラス・実推定関数の入出力契約を確認するC++テストを追加。Pythonテストを画像保存までの統合検証、連番・非上書き、入力・保存先の異常検証へ更新。

### 動作確認

- C++17構文チェック・ビルド成功。2×2画像による個別2/2件・統合2/2件・異常系6/6件、全10件合格。目視チェックは事前4/8項目から完了8/8項目へ更新。
- 検証には既存モジュールのHEAD版を使用。実写サイズの推定、推定精度、VS CodeのGUI操作は未検証。既存推定処理の密行列により、設定先の実写サイズでの実行にはメモリ使用量の改善が必要。

## v11.1.0（2026-12-04）

### `src/convertC++/modules/depthFromDefocus.cpp`・`src/convertC++/include/depthFromDefocus.hpp`

- `_makeDepthColorImage()`でTURBOの256色の色対応表を作成し、`cv::flip()`で逆順にして適用するよう変更。近い深度を青系、遠い深度を赤系で表示する。
- 色インデックスの計算式・返却行列は従来どおり維持。RGB画像とTURBO適用直後のBGR画像、および保存される深度PNGへ反転した配色を反映する。

### `src/other/test/_makeDepthColorImageTest.cpp`・`src/other/test/saveDepthFromDefocusImagesTest.cpp`

- 反転TURBOの近端・中間・遠端と範囲外、設定変更時の固定RGB/BGR期待値を更新。

### 動作確認

- C++構文チェック・ビルド成功。色変換23/23件、画像保存39/39件、全62件合格。更新後の目視チェック6/6項目達成。
- 保存PNGの全画素と実推定結果からの保存を確認。実入力で再現できないOpenCV内部例外と、2枚目だけの保存失敗は未検証。

## v11.0.0（2026-12-04）

### `src/convertC++/modules/depthFromDefocus.cpp`・`src/convertC++/include/depthFromDefocus.hpp`

- `dfd::Output::saveDepthFromDefocusImages()`を宣言・実装。深度マップとRGBのAIF画像から、`AIFImage_0001.png`・`depthColor_0001.png`のPNG2枚を指定先へ保存する。
- AIF画像はCHWから保存用配列へ変換し、小数部を切り捨ててRGBからBGRへ変換。深度の可視化には呼び出し時の`DfDDefaults::nearDepth`・`farDepth`と実装済みの色変換関数を使用する。
- 保存先の親階層を作成し、2枚とも未使用の最小連番を選ぶ。同名ファイル・ディレクトリ・リンク切れのシンボリックリンクを避け、既存データを上書きしない。
- shape・値域・設定を保存開始前に検証し、不正入力と保存失敗を日本語の例外で通知する。

### `src/other/test/saveDepthFromDefocusImagesTest.cpp`

- PNG読み戻しによる全画素比較、連番・非上書き、設定変更、実推定結果との接続、入力・I/O異常を確認する専用テストを追加。

### 動作確認

- C++構文チェック・VS Codeタスクに基づくビルド成功。個別8/8件・統合1/1件・異常系30/30件、全39件合格。目視チェック7/7項目達成。
- 実際に書き込み権限のない専用ディレクトリで保存失敗と例外メッセージを確認。
- 実入力で再現できないOpenCV内部変換例外と、2枚目だけが保存に失敗する状況は未検証。

## v10.0.0（2026-12-04）

### `src/convertC++/modules/depthFromDefocus.cpp`・`src/convertC++/include/depthFromDefocus.hpp`

- `dfd::Output::_makeDepthColorImage()`を宣言・実装。正の深度を指定範囲へ制限し、四捨五入した0〜255の色インデックスへ変換してTURBOを適用する。
- RGB画像`(3,H,W)`、色インデックス行列`(H,W)`、TURBO適用直後のBGR画像`(3,H,W)`を返す。画像はuint8の所有データで、入力は変更しない。
- 深度のshape・値域と表示範囲を検証し、不正入力には日本語の`std::invalid_argument`を送出。OpenCV処理例外は日本語の`std::runtime_error`へ変換する。
- 画像保存主関数は未実装。今回の関数は色変換のみを行う。

### `src/other/test/_makeDepthColorImageTest.cpp`

- 既知値、範囲外の制限、2次元画素位置、四捨五入、3つの戻り値、異常入力を確認する専用テストを追加。

### 動作確認

- C++構文チェック・VS Codeビルドタスクに基づくビルド成功。個別4/4件・異常系19/19件、全23件合格。目視チェック6/6項目達成。
- VS CodeタスクとCode Runnerへ`opencv_imgproc`のリンク指定を追加。
- 実入力で再現できないOpenCV内部例外の変換、未実装の保存主関数との統合は未検証。

## v9.1.0（2026-12-04）

### `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`

- 画像ディレクトリと拡張子を`main()`内の`directoryPath`・`extension`で指定する形に変更。コマンドライン引数を不要にし、既存のVS Code実行設定で起動できるようにした。
- 初期設定は`data/inputs/focalStacks/focusRange_1.00-1.40m_step_0.10m`と`jpg`。入力先を変更するときは、この2つの設定値を編集して再ビルドする。

### `src/other/test/evaluateDepthFromDefocusAccuracyTest.py`

- 引数なし起動を検証するテストへ更新。各ケースの作業ディレクトリに入力を準備し、既存データや実装を差し替えずに検証する。廃止したコマンドライン引数の検証は削除。

### 動作確認

- C++・Pythonの構文チェック、既存VS Codeビルドタスクによるビルドに成功。統合テスト1/1件、異常系テスト5/5件、全6件合格。
- VS Code実行タスクと同じ設定で、保存済み実画像5枚を引数なしで読み込み、shape・ファイル名・全光学パラメータの表示が期待値と一致。
- VS CodeのGUIでのボタン操作、画像形式の網羅的な検証、深度推定精度は未検証。

## v9.0.0（2026-12-03）

### `src/convertC++/evaluateDepthFromDefocusAccuracy.cpp`

- 入力読み込み用の実行コードを追加。コマンドライン引数で画像ディレクトリと拡張子を受け取り、既存の`DfD::Input`でRGB画像群`(K, C, H, W)`と`params.json`の光学パラメータを取得する。
- shape、焦点距離、開口径、画素幅、辞書順の画像名と対応する合焦距離を表示する。引数不正・読み込み失敗・画像枚数と合焦距離の要素数不一致ではエラーを表示して終了する。
- 入力読み込みは実装済み。深度推定・精度評価処理は未完成。

### `src/other/test/evaluateDepthFromDefocusAccuracyTest.py`

- 実行ファイルを直接呼び出し、既知画像とJSONによる読み込み結果、引数・ファイル・要素数・JSONの異常系を検証するテストを追加。

### 動作確認

- C++構文チェック・ビルドとPythonテストコードの構文チェックに成功。統合テスト1/1件、異常系テスト8/8件、全9件合格。
- Command Line ToolsのSDKと既存プロジェクトのarm64版OpenCVを使用。OpenCVの実行時検索パスを設定して全テストを実行。
- 実写データによる読み込みと画像形式の網羅的な検証、深度推定精度は未検証。

## v8.0.0（2026-12-01）

- `v7.0.0`以降のコミット済みコード（2026-11-30〜2026-12-01、最終コミット`4579339`）を反映。新規テストの追加とコードファイルの改名・削除を含むため、メジャーバージョンを更新。

### `src/convertC++/include/depthFromDefocus.hpp`

- 画像群とファイル名を返す`loadImagesFromDirectory`、光学パラメータを返す`loadOpticalParametersFromDirectory`を宣言。
- `optimizeDepthMap`の戻り値を深度マップ・最後の画素の探索区間2値・最後の画素のMSEの4要素へ変更。
- 既定値の名前空間を`depthFromDefocusDefaults`から`DfDDefaults`へ短縮し、宣言の省略引数を更新。`makeGaussianWeight`を内部用の`_makeGaussianWeight`へ改名。

### `src/convertC++/modules/depthFromDefocus.cpp`

- `loadImagesFromDirectory`を追加。指定ディレクトリ直下から拡張子が一致する通常ファイルを収集し、ファイル名の辞書順に読み込む。拡張子は大文字小文字と先頭ドットの有無を吸収する。
- OpenCVで読み込んだBGR画素をRGBのdouble値へ変換し、正規化・リサイズせずに`(K, C=3, H, W)`のTensorと同じ順序の拡張子付きファイル名配列を返す。対象なし・読み込み失敗・画像サイズ不一致などには日本語の例外を送出。
- `loadOpticalParametersFromDirectory`を追加。`params.json`をOpenCVで解析し、`focalLength`・`focusDistance`・`apertureDiameter`・`pixelSize`を元の値・単位・配列順で返す。ファイル・JSON・必須キー・数値型の不正を`std::runtime_error`で通知。物理値域や画像枚数との整合は呼び出し側で保証する。
- `optimizeDepthMap`で最後の画素の黄金分割探索における2評価点の小さい方のMSEを保持し、第4戻り値として返す。
- 既定値の参照を`DfDDefaults`へ更新し、Gaussian重みの定義と呼び出しを`_makeGaussianWeight`へ統一。名称変更による計算処理の変更なし。

### `src/convertC++/test.cpp`

- 既知AIF画像・真値深度・光学条件から、実`makeGaussianBlurKernel`と実`calcBlurPixel`で焦点スタックを生成する`makeFocalStackImages`を追加。生成画像と`K, C, H, W`を返す。
- 移植段階ごとに読み込み画像のshape・ファイル名、生成画像のチャネル別表示を確認する処理を追加・更新。最終コミットでは5つの合焦距離から生成した画像を`FocalStack`へ渡し、推定深度とチャネル別AIF画像を表示する。
- 生成側と推定側の局所カーネルサイズを3に合わせ、AIF画像の表示精度を有効数字7桁に設定。

### `src/convertC++/tempCodeRunnerFile.cpp`

- 補助点・カーネル行列・観測画像の内部配列・ステップサイズを用意するコード断片を追加。ヘッダーと実行入口を含まないため、単独実行用プログラムとしては未完成。

### `src/convertC++/tensorShuffle.cpp`

- Tensorの軸入れ替えを表示するデモファイルを削除。

### `src/modules/depthFromDefocus.py`

- `makeGaussianWeight`を内部用の`_makeGaussianWeight`へ改名し、`calcGaussianWeightedSharpness`からの呼び出しを更新。引数・計算・戻り値の変更なし。

### `src/other/test/_makeGaussianWeightTest.py`

- `makeGaussianWeightTest.py`から改名し、import・直接呼び出し・対象関数名の表示を`_makeGaussianWeight`へ更新。

### `src/other/test/calcGaussianWeightedSharpnessTest.py`

- Gaussian重みを直接呼ぶテストの関数参照と表示を`_makeGaussianWeight`へ更新。

### `src/other/test/loadImagesFromDirectoryTest.cpp`

- 読み込み順とファイル名、RGB変換、グレー・RGBA・JPEGの読み込み、`(K, C, H, W)`の全要素と`FocalStack`への接続を確認する専用テストを追加。ディレクトリ・画像・サイズ・拡張子の異常系も確認。

### `src/other/test/loadOpticalParametersFromDirectoryTest.cpp`

- 光学値と合焦距離配列順の保持、`FocalStack`への接続、ファイル欠落・JSON不正・キー不足・型違反を確認する専用テストを追加。

### `src/other/test/optimizeDepthMapTest.cpp`

- 実装の4要素tupleに型チェックを合わせ、第4戻り値MSEの固定期待値・有限性・値域・表示を追加。既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/alternatingMinimizationTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/calcDataCostTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/calcDepthMSETest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/goldenSectionSearchTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/gridSearchTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/initAIFImageTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/makeGaussianBlurKernelTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/makeGaussianFullKernelTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### `src/other/test/optimizeAIFImageTest.cpp`

- 既定値の参照を`DfDDefaults`へ更新。

### 動作確認

- 保存済み記録では、画像読み込みのKCHW返却変更時に専用12件と回帰8件の20/20件、光学パラメータ読み込み追加時に専用14件・画像読み込み12件・回帰8件の34/34件が合格。証跡は`data/test_results/loadImagesFromDirectoryCpp/v6.1.0_3524086_20261130_181824.txt`と`data/test_results/loadOpticalParametersFromDirectoryCpp/v6.1.0_50095ce_20261130_183121.txt`。
- `optimizeDepthMap`のテスト修正では、コミット対象版の専用6/6件が合格。テスト実行時の作業版では22ファイル229/229件も合格しているが、未コミットの名前空間変更を含む当時の結果として区別する。証跡は`data/test_results/optimizeDepthMapCpp/v6.1.0_d360152_20261201_002131.txt`。
- `DfDDefaults`への短縮では、専用・関連31/31件が作業版とコミット対象版で合格。証跡は`data/test_results/DfDDefaults/v6.1.0_5f6e83b_20261201_003509.txt`。
- Python版の改名では、構文・import確認と`_makeGaussianWeight`14/14件、鮮鋭度集約16/16件が合格。証跡は`data/test_results/_makeGaussianWeight/v7.0.0_d1eab1d_20261201_003450.txt`と`data/test_results/calcGaussianWeightedSharpness/v7.0.0_d1eab1d_20261201_003450.txt`。
- C++版の改名では、構文・ビルド確認とデータコスト計算4/4件が合格。初回はOpenCV共有ライブラリの検索に失敗したため、実行環境の検索パスを指定して再実行した。証跡は`data/test_results/_makeGaussianWeight/v7.0.0_4579339_20261201_003830.txt`。
- 上記は各時点の保存済み結果で、関連ケースは重複するため合算しない。今回のREADME更新ではC++・Pythonテストを再実行していない。
- 未検証: VS CodeのUI操作、画像形式の網羅、実写のEXIF・精度・性能、任意画像での収束。作業中の`DfD`名前空間への整理・他のC++関数の接頭辞変更・デモの編集・ファイル削除など、現在の未コミット変更は本項の対象外。大規模リファクタリングは未完成。

## v7.0.0（2026-11-29）

- `v6.1.0`以降のコミット済みコード（2026-11-20〜2026-11-29、最終コミット`d7285be`）を反映。C++実装・ヘッダー・デモ・関数別テストの新規追加に伴い、メジャーバージョンを更新。

### `src/convertC++/include/depthFromDefocus.hpp`

- Eigenの行列とTensorを使うC++版の`FocalStack`と、初期AIF生成・深度探索・AIF最適化・交互最適化・`depthFromDefocus`の公開インターフェースを追加。
- `depthFromDefocusDefaults`へ標準偏差・平滑化重み・カーネルサイズ・探索条件・反復条件を集約。`inline`変数として実行中に変更でき、省略引数で参照する構成にした。C++版の遠側探索上限の初期値は10m。
- 画像を`(C, H, W)`、焦点スタックを`(K, C, H, W)`、内部の画像行列を`(C, HW)`・`(C, KHW)`として定義。確認用の中間値も`std::pair`・`std::tuple`で返す。

### `src/convertC++/modules/depthFromDefocus.cpp`

- `FocalStack`で画像・光学パラメータを保持し、高さ・幅をTensorから取得。`getFlattenedImage`と`makeAllImage`で画素を`y * W + x`の順に並べ、画像順に結合する処理を実装。
- `makeGaussianWeight`で半径`ceil(2 * mu)`の正規化Gaussian重みを生成。`calcGaussianWeightedSharpness`で画像外を0として集約し、鮮鋭度と重みを返す。
- `calcPixelGradientStrength`でチャネル別Sobel勾配、勾配強度、チャネル統合、指数変換を実装。`calcDataCost`で画像を正規化してデータコストを格納し、最後の画像の鮮鋭度も返す。
- `calcTotalCost`でデータ項と右・下の近傍平滑化項を計算。`determineLabelsByAlphaExpansion`で候補ラベルを順に評価し、総コストが厳密に減少する更新を採用。`initAIFImage`で選択画像の全チャネル値から初期AIF画像を合成し、ラベルマップも返す。
- `calcMSE`で内部行列の平均二乗誤差を求め、差分行列と要素数も返す。`makeGaussianBlurKernel`で光学条件から局所カーネルを生成し、錯乱円直径・半径・正規化前カーネルも返す。`calcBlurPixel`で画像外を0とする局所積和を計算。
- `gridSearch`で候補深度ごとの実MSEを比較し、探索区間・最終候補の画素行列・MSE配列・候補深度配列を返す。`calcDepthMSE`と`goldenSectionSearch`で単一候補の評価と区間更新を行い、`optimizeDepthMap`で画素ごとの深度を更新。
- `makeGaussianFullKernel`で局所重みを`(KHW, HW)`の密行列へ配置。画像外の重みを除外し、境界で再正規化しない。
- `calcFISTAUpdate`で残差・勾配・更新候補を計算して0〜255へ投影。`calcLipschitz`のべき乗法、`FISTA`の加速反復、次回用反復回数の引き継ぎ、`optimizeAIFImage`の画像と列ベクトル間の変形・復元を実装。勾配更新・べき乗法・FISTAの計算途中の非有限値などには`std::domain_error`を送出。
- `alternatingMinimization`で深度更新・カーネル生成・AIF更新・チャネル別行列積・実MSE判定を接続。既定では最大40周回、目標MSEは0.01で、FISTAの次回用回数を保持する。深度・AIF画像に加え、最終内部行列・ボケ画像・MSEを返す。
- `depthFromDefocus`で実`initAIFImage`と実`alternatingMinimization`を呼び出し、深度マップ`(H, W)`とAIF画像`(C, H, W)`の順に返す。
- C++版は入力の型・shape・値域などの前提条件を呼び出し側で保証する構成で、Python版と同等の入力チェックは実装していない。実画像の精度・収束・性能評価は未完成。

### `src/convertC++/test.cpp`

- 各移植段階で実関数を呼び出し、中間値・形状・出力を表示する確認処理を追加・更新。最終コミットでは2画像・2チャネル・3×3の焦点スタックを実`depthFromDefocus`へ渡し、深度マップとチャネル別AIF画像を表示する。
- 戻り値の追加・変更に合わせて構造化束縛と表示順を更新。自動比較を行う関数別テストは`src/other/test/`へ分離。

### `src/convertC++/tensorShuffle.cpp`

- Eigen Tensorの軸入れ替えを、各要素の添字と値を付けて表示するデモを追加。コミット済み版は`(C, H, W) = (2, 2, 3)`から`(H, W, C) = (2, 3, 2)`へ変換し、`output(y, x, c) = input(c, y, x)`の対応を表示する。

### `src/modules/depthFromDefocus.py`

- ラベル決定・グリッド探索・黄金分割探索・FISTA・交互最適化のデバッグ用進捗表示をコメントアウト。データコスト計算にもコメントアウトした進捗表示を追加。計算処理と入出力の変更なし。

### `src/other/test/FocalStackTest.cpp`

- 4次元画像の保持、平坦化と画像順の連結を確認するC++専用テストを追加。

### `src/other/test/calcPixelGradientStrengthTest.cpp`

- Sobel勾配と5つの戻り値を確認するC++専用テストを追加。

### `src/other/test/calcDataCostTest.cpp`

- 画像の正規化、データコストの軸順と鮮鋭度を確認するC++専用テストを追加。

### `src/other/test/calcTotalCostTest.cpp`

- データ項・平滑化項・総コストを確認するC++専用テストを追加。

### `src/other/test/determineLabelsByAlphaExpansionTest.cpp`

- 候補更新と最終コストを確認するC++専用テストを追加。

### `src/other/test/initAIFImageTest.cpp`

- 画素・チャネルの選択、ラベル、平滑化重みを確認するC++専用テストを追加。

### `src/other/test/calcMSETest.cpp`

- MSE、差分行列、全要素数を確認するC++専用テストを追加。

### `src/other/test/calcBlurPixelTest.cpp`

- 局所積和、チャネル対応、画像境界を確認するC++専用テストを追加。

### `src/other/test/makeGaussianBlurKernelTest.cpp`

- 局所カーネルと正規化前の中間値を確認するC++専用テストを追加。

### `src/other/test/gridSearchTest.cpp`

- 候補評価と探索区間、画素行列・MSE・深度配列を確認するC++専用テストを追加。

### `src/other/test/calcDepthMSETest.cpp`

- 実カーネル・局所積和による候補深度のMSEを確認するC++専用テストを追加。

### `src/other/test/goldenSectionSearchTest.cpp`

- 実MSEによる区間更新と探索中間値を確認するC++専用テストを追加。

### `src/other/test/optimizeDepthMapTest.cpp`

- 画素ごとの深度探索と最後の画素の探索区間を確認するC++専用テストを追加。

### `src/other/test/makeGaussianFullKernelTest.cpp`

- 既知行列との比較、局所重みの配置と境界を確認するC++専用テストを追加。

### `src/other/test/calcFISTAUpdateTest.cpp`

- 既知の勾配更新、上下限投影、中間値と計算異常を確認するC++専用テストを追加。

### `src/other/test/calcLipschitzTest.cpp`

- 既知固有値、べき乗法の中間値と計算異常を確認するC++専用テストを追加。

### `src/other/test/FISTATest.cpp`

- 加速更新、次回反復回数、最終加速係数・補助点を確認するC++専用テストを追加。

### `src/other/test/optimizeAIFImageTest.cpp`

- 画像の変形・復元、更新前後の列ベクトルと反復回数を確認するC++専用テストを追加。

### `src/other/test/alternatingMinimizationTest.cpp`

- 深度・AIFの実接続、最終内部行列・ボケ画像・MSEを確認するC++専用テストを追加。

### `src/other/test/depthFromDefocusTest.cpp`

- 実初期化・実交互最適化の接続、公開2出力の形状・値域を確認するC++専用テストを追加。

### 動作確認

- 保存済みの2026-11-29の結果では、`depthFromDefocus`の表示確認と専用・関連テスト26/26件が合格（個別13、統合13）。証跡は`data/test_results/depthFromDefocusCppDisplay/v6.1.0_d7285be_20261129_115541.txt`。
- 同日の段階別記録では、`optimizeAIFImage`の表示・専用・関連テスト43/43件、`FISTA`の表示・専用・関連テスト30/30件、`alternatingMinimization`の専用・関連テスト42/42件が合格。関連ケースが重複するため合算しない。
- 対応する証跡は`data/test_results/optimizeAIFImageCpp/v6.1.0_4cf8bcc_20261129_081352.txt`、`data/test_results/FISTACpp/v6.1.0_89d9aaf_20261129_065103.txt`、`data/test_results/alternatingMinimizationCpp/v6.1.0_e35245a_20261129_084103.txt`。各時点で構文確認・ビルド・実行の成功を記録。
- これらは各コミット・実行条件に対応する過去の結果。今回のREADME更新ではC++・Pythonテストを再実行しておらず、現在の未コミット変更を検証した結果ではない。
- 未検証: 実画像・真値に対する深度精度、任意画像での最適化の収束と性能。有限回のべき乗法の厳密な上界保証や、密な全体カーネル行列を使う構成での大画像処理の課題も残る。
- 作業ツリーにあるC++ヘッダー・実装・表示コードの修正、`tensorShuffle.cpp`の削除、生成物などの未コミット変更は本項に含めていない。

## v6.1.0（2026-11-18）

- コミット`f482c90`のコード変更を反映。既存ファイル内の深度探索条件の変更に伴い、マイナーバージョンを更新。

### `src/modules/depthFromDefocus.py`

- `FAR_DEPTH`を`10.0`から`5.0`へ変更し、深度探索の既定の遠側上限を5mへ変更。
- `determineLabelsByAlphaExpansion`、`gridSearch`、`goldenSectionSearch`、`FISTA`、`alternatingMinimization`へ、候補ラベル・深度候補・反復回数の進捗表示を追加。
- Sobel勾配の初期化・走査範囲とGaussian重み計算時の数値エラー許容に説明コメントを追加。`gridSearch`内のMSEを受け取る変数名を`mse`へ統一。

### `src/evaluation/evaluateDepthFromDefocusAccuracybyFocalStackNum.py`

- PNG用の軸順・型変換、枚数別の出力ファイル名、入力ディレクトリ内のフォルダを拒否する処理へ説明コメントを追加。処理と入出力の変更なし。

### `src/other/test.py`

- ファイル内の旧仮置き実装、`gridSearch`の小規模テスト、`makeGaussianFullKernel`の9×9行列表示処理を削除。`src/other/test/`内の関数別テストファイルは保持。
- 錯乱円の実直径を計算・表示する処理と、2×2のRGB配列を`transpose`と`reshape`でそれぞれ`(C, H, W)`へ変換して結果を比較表示する処理へ変更。期待値との自動比較は行わない。

### 動作確認

- このコード変更に対応するテスト実行記録は確認できていない。今回のREADME更新ではPythonテストを実行しておらず、深度探索上限の変更後の推定結果と進捗表示は未検証。
- 作業ツリーにある進捗表示のコメントアウトと未追跡のC++コードは、本項の対象であるコミット`f482c90`に含まれない。

## v6.0.0（2026-11-16）

- `v5.2.3`以降のコミット済みコード（2026-10-27〜2026-11-16）をまとめた更新。評価コードと関数別テストファイルの新規追加に伴い、メジャーバージョンを更新。

### `src/modules/depthFromDefocus.py`

- `FocalStack.img`を`(K, C, H, W)`へ統一し、高さ・幅を画像shapeから取得。`getFlattenedImage`で指定画像を`(C, HW)`へ変形し、`makeAllImage`で`(C, KHW)`へ結合。
- `initAIFImage`で画像ごとのデータコストとラベルを求め、選択画像の同一座標から全チャネルを取り出して`(C, H, W)`の初期AIF画像を生成。
- `calcPixelGradientStrength`のSobel勾配、`makeGaussianWeight`の正規化Gaussian重み、`calcGaussianWeightedSharpness`の局所集約、`calcDataCost`の正規化と`(K, H, W)`のコスト格納を実装。
- `determineLabelsByAlphaExpansion`でラベル0から候補を順に比較し、`calcTotalCost`のデータ項と右・下の近傍平滑化項を含む総コストが減少する更新を採用。
- `makeGaussianBlurKernel`で光学条件からボケ半径と正規化局所カーネルを生成。既定の最大サイズは17、最小ボケ半径の閾値は2pixelとし、小さい半径では中心だけが1のカーネルを返す。`calcBlurPixel`の局所積和と`calcMSE`の平均二乗誤差計算を実装。
- `gridSearch`の深度候補評価と`goldenSectionSearch`の区間探索、`calcDepthMSE`の候補深度による画素生成・MSE集約、`optimizeDepthMap`の画素ごとの深度更新を実装。`gridSearch`は近側・遠側の深度と候補順のMSE配列を返す。
- `makeGaussianFullKernel`で局所カーネルを`(KHW, HW)`のNumPy配列へ配置。ゼロ要素も保持し、境界外を除外して再正規化しない。局所カーネルの最大サイズ指定を追加し、SciPy依存を削除。
- `calcLipschitz`でべき乗法による最大固有値の近似からステップ幅用の値を算出。`calcFISTAUpdate`でチャネルごとの残差・勾配・更新候補を計算し、画素値を0〜255へ投影。
- `FISTA`で`(C, HW, 1)`の内部配列を用いた反復更新を実装。`optimizeAIFImage`は更新結果を画像へ戻し、`(C, H, W)`のAIF画像と次回用反復回数を返す。`alternatingMinimization`で深度更新・カーネル生成・AIF更新・チャネル別ボケ生成・MSE判定を接続し、反復回数を次の周回へ引き継ぐ。
- `depthFromDefocus`は深度マップ`(H, W)`、AIF画像`(C, H, W)`の順に返す。各処理の入力検証と日本語の処理フローコメントを整備。

### `src/modules/myCameraCalibration.py`

- `depthFromDefocus`の戻り値を`depthMap, aifImage`の順で受け取るよう修正し、動作確認用の焦点スタックを4次元入力へ変更。
- `recoverRealScaleTranslation`は単位並進をコピーして返す仮置きのまま。実長スケールの並進復元は未完成。

### `src/evaluation/evaluateDepthFromDefocusAccuracybyFocalStackNum.py`

- 番号順のJPEGと`params.json`を読み込み、RGB画像を`(N, 3, H, W)`のfloat配列へ変換して`FocalStack`を生成する評価コードを追加。`.jpg`と`.JPG`を受け付け、欠番・重複・命名規則外のファイルを拒否。
- 使用枚数を2枚から全枚数まで増やし、先頭K枚で深度推定を実行。深度を`depthMap_K0002.csv`形式、AIF画像をRGB・uint8へ変換して`AIFImage_K0002.png`形式で`data/outputs/evaluation/`配下へ保存する処理を実装。
- 各試行の入力条件と保存先を表示し、例外が発生した場合は後続の枚数の処理を停止。実画像全体の評価は未完成。

### `src/other/test.py`

- 実装モジュールの`gridSearch`を直接呼ぶ小規模テストを追加し、鮮明画像とボケ画像を別々に用意して、深度1〜5mの5候補のMSEと返却区間を比較。
- `makeGaussianFullKernel`へ3×3の局所カーネルサイズを指定し、生成した9×9行列の全要素と画素順序を表示する確認処理を追加。

### `src/other/test/FocalStackTest.py`

- 4次元入力、画像平坦化、全画像結合を確認する専用テストを追加・更新。

### `src/other/test/depthFromDefocusTest.py`

- 初期AIF生成と交互最適化の接続、戻り値順序を確認する専用テストを追加・更新。

### `src/other/test/initAIFImageTest.py`

- ラベルに対応する同一座標の全チャネル選択を確認する専用テストを追加・更新。

### `src/other/test/calcDataCostTest.py`

- 画像正規化と画像順のデータコスト格納を確認する専用テストを追加・更新。

### `src/other/test/calcPixelGradientStrengthTest.py`

- Sobel勾配と各中間値を確認する専用テストを追加・更新。

### `src/other/test/calcGaussianWeightedSharpnessTest.py`

- Gaussian重み付きの局所集約を確認する専用テストを追加・更新。

### `src/other/test/makeGaussianWeightTest.py`

- Gaussian重みの既知値・対称性・正規化を確認する専用テストを追加・更新。

### `src/other/test/determineLabelsByAlphaExpansionTest.py`

- 候補ラベルの比較と総コストが減少する更新を確認する専用テストを追加・更新。

### `src/other/test/calcTotalCostTest.py`

- データ項と右・下の近傍平滑化項を確認する専用テストを追加・更新。

### `src/other/test/makeGaussianBlurKernelTest.py`

- ボケ半径の閾値、Gaussianカーネルの正規化を確認する専用テストを追加・更新。

### `src/other/test/calcBlurPixelTest.py`

- 局所積和、画像境界、チャネル分離を確認する専用テストを追加・更新。

### `src/other/test/calcMSETest.py`

- 既知入力の平均二乗誤差と値域条件を確認する専用テストを追加・更新。

### `src/other/test/gridSearchTest.py`

- 候補順のMSE配列、最良候補と返却区間を確認する専用テストを追加・更新。

### `src/other/test/goldenSectionSearchTest.py`

- 探索区間の更新、停止条件、実MSEとの接続を確認する専用テストを追加・更新。

### `src/other/test/calcDepthMSETest.py`

- 候補深度での画素生成とMSE集約を確認する専用テストを追加・更新。

### `src/other/test/optimizeDepthMapTest.py`

- 画素ごとの深度探索と探索範囲を確認する専用テストを追加・更新。

### `src/other/test/makeGaussianFullKernelTest.py`

- 局所重みの行列配置、画像境界、画素順序を確認する専用テストを追加・更新。

### `src/other/test/calcLipschitzTest.py`

- べき乗法の既知値と有限性を確認する専用テストを追加・更新。

### `src/other/test/calcFISTAUpdateTest.py`

- 既知の勾配更新、上下限投影、中間値、入力保持を確認する専用テストを追加・更新。

### `src/other/test/FISTATest.py`

- 加速反復の既知軌跡、範囲外の補助点、例外伝播を確認する専用テストを追加・更新。

### `src/other/test/optimizeAIFImageTest.py`

- 画像復元、画素順序、次回用反復回数を確認する専用テストを追加・更新。

### `src/other/test/alternatingMinimizationTest.py`

- 深度・AIF更新の接続、MSEによる終了、反復回数の引き継ぎを確認する専用テストを追加・更新。

### `src/other/test/evaluation/evaluateDepthFromDefocusAccuracybyFocalStackNum.py`

- RGB・軸順・float変換、先頭K枚の選択、K=2・3の実推定、PNG用変換、保存予定パス、入力保持、異常系を確認する読み取り専用テストを追加。

### 動作確認

- 2026-11-11のコミット`73af51f`に対応する保存済み結果では、構文・importチェックと23スイートの1097/1097件が合格。結果は`data/test_results/<対象名>/v5.2.3_73af51f_20261111_143402.txt`へ保存済み。
- 2026-11-16のブランチ変更記録では、枚数別評価コードの構文・importチェックと専用テスト94/94件（個別10、統合2、異常系82）が合格。テスト時の依存モジュールには未コミット変更が含まれ、対象仕様の書き込み禁止に従い結果txtは未保存。
- 今回はREADMEのみを更新し、Pythonテストは再実行していない。上記は記録された各時点の結果であり、現在の未コミット変更の合格を示すものではない。
- 未検証: CSV・PNGの実保存・上書き、保存を含む評価コード全体の実行、ファイル破損などのI/O異常系、実画像の正解深度による精度評価、任意の入力での最適化精度・収束。有限回のべき乗法による値は厳密な上界を保証しない。
- 実画像1920×1280・K=2では、密な全体カーネル行列1個に約96.6TB（1要素8バイト）が必要となるため、実画像全体の推定は未実行。実画像を処理できる計算方式の検討が残る。

## v5.2.3（2026-10-22）

### `src/modules/depthFromDefocus.py`

- `FocalStack.makeAllImage`について、チャネル数を列数とする空配列の生成処理を説明する日本語コメントを追加
- 焦点スタック内の各画像を縦方向へ結合する処理を説明する日本語コメントを追加
- `FocalStack.makeAllImage`の処理内容、引数および戻り値に変更なし

### 動作確認

- `.venv/bin/python`で`src/modules/depthFromDefocus.py`の構文チェックに合格
- `FocalStack`のimportチェックに合格
- FocalStackの個別テスト1件、統合テスト1件、異常系テスト9件の全11件に合格
- FocalStackのテストとコードを目視確認し、問題なく動作することを確認

## v5.2.2（2026-10-22）

### `src/modules/depthFromDefocus.py`

- FocalStackテストの入力表示を、引数名だけでなく型と具体的な値まで確認できる形式へ変更
- `np.ndarray`の入力について、shape、要素の型および全要素を表示する処理を追加
- 異常系テストでも、変更した不正値だけでなく、対象へ同時に渡す全引数を表示するよう変更
- 表示用入力と実際のテスト入力を共通の引数生成処理から作成し、両者が一致する構成へ変更

### 動作確認

- `.venv/bin/python`で`src/modules/depthFromDefocus.py`の構文チェックに合格
- `FocalStack`のimportチェックに合格
- FocalStackの個別テスト1件、統合テスト1件、異常系テスト9件の全11件に合格
- 正常系と異常系の全ケースで、実際に渡す入力の型と具体的な値が省略されず表示されることを確認

## v5.2.1（2026-10-21）

### `src/modules/depthFromDefocus.py`

- `TEST_TARGET`の値によって、同一ファイル内のFocalStackテストとDepth from Defocusテストの実行・表示対象を切り替える処理を追加
- `TEST_TARGET = "FocalStack"`を設定し、FocalStackに関するテストだけを実行・表示する構成へ変更
- テスト番号と種類別集計を、選択した対象の実行件数だけで採番・集計するよう変更
- Depth from Defocusのテストコードは同一ファイル内に保持し、対象外の場合は実行しない

### 動作確認

- `.venv/bin/python`で`src/modules/depthFromDefocus.py`の構文チェックに合格
- `FocalStack`のimportチェックに合格
- FocalStackの個別テスト1件、統合テスト1件、異常系テスト9件の全11件に合格
- ターミナルにFocalStackのテストと集計だけが表示されることを確認

## v5.2.0（2026-10-21）

### `src/modules/depthFromDefocus.py`

- `FocalStack`へ、`img`と`focusDistance`の要素が浮動小数点型であることを検証する処理を追加
- `FocalStack.makeAllImage`を、焦点スタック内の画像を先頭から順に結合してshape `(KHW, C)`の配列を返す処理へ変更
- `FocalStack.makeAllImage`の既知入出力テストと、初期化時の全プロパティおよび`allImg`を確認する統合テストを追加
- `FocalStack`の`None`、不適切な要素型、画素値範囲、光学値、画像枚数に対する異常系テスト9件を追加
- 既存の`depthFromDefocus`テストと合わせ、個別テスト3件、統合テスト2件、異常系テスト18件を1回で実行する構成へ変更

### `src/modules/myCameraCalibration.py`

- 動作確認用の`FocalStack`を、画像と光学パラメータを指定して初期化するよう変更
- `myExtrinsicParameterCalibration`の処理内容、引数、戻り値に変更なし

### 動作確認

- `.venv/bin/python`（Python 3.12.3、NumPy 1.26.4）で`depthFromDefocus.py`と`myCameraCalibration.py`の構文チェックに合格
- `FocalStack`と`src.modules.myCameraCalibration`のimportチェックに合格
- 個別テスト3件、統合テスト2件、異常系テスト18件の全23件に合格
- `src/modules/myCameraCalibration.py`の直接実行に合格し、期待する回転行列と並進ベクトルの出力を確認
- `FocalStack`の初期化と`makeAllImage`の処理フローについて、目視チェックリスト全5項目を確認

## v5.1.0（2026-10-20）

### `src/modules/depthFromDefocus.py`

#### 実装

- `FocalStack`の初期化処理を実装し、画像、焦点距離、合焦距離、レンズ開口径、ピクセルサイズをプロパティとして保持
- `FocalStack.makeAllImage`を実装し、焦点スタック内の画像を結合した`allImg`を生成
- 画素値が0以上255以下、各光学値が0より大きいこと、および画像枚数と合焦距離数が一致することを検証
- `depthFromDefocus`でも入力された`FocalStack`の数値条件を検証し、違反時に`ValueError`を送出
- `initAIFImage`の仮置き処理を、焦点スタックの平均から非空のAIF画像を返す処理へ変更
- `alternatingMinimization`の仮置き処理を、非空の深度マップとAIF画像を返す処理へ変更
- `initAIFImage`と`alternatingMinimization`の最適化アルゴリズムは未完成

#### テストコード

- テストを`個別テスト`、`統合テスト`、`異常系テスト`に分類し、分類ごとに採番
- 各テストの対象関数、概要、入力、実行コード、期待条件、期待出力、実際の出力、比較結果、合否を日本語で表示
- テスト用モックへ置き換えず、実際の関数へ既知入力を直接渡して期待出力と比較する方式へ変更
- 個別テストで`initAIFImage`と`alternatingMinimization`が空でない2次元配列を返すことを確認
- 統合テストで、shape `(1, 4)`の深度マップとshape `(4, 3)`のAIF画像について、型、shape、既知出力、不変条件を確認
- 異常系テストで、`None`、不適切な型1種類、画素値範囲、各光学値、画像枚数と合焦距離数の不一致を個別に確認

### 動作確認

- `.venv/bin/python`（Python 3.12.3、NumPy 1.26.4）で構文チェックと`src.modules.depthFromDefocus`のimportチェックに合格
- 個別テスト2件、統合テスト1件、異常系テスト9件の全12件に合格
- `depthFromDefocus`が`initAIFImage`、`alternatingMinimization`を順に呼び出し、深度マップとAIF画像を返す処理フローを目視確認
- テストコードの入力、期待条件、期待出力、実際の出力および合否判定をユーザーが目視確認

## v5.0.1（2026-10-20）

### `src/modules/myCameraCalibration.py`

- `myExtrinsicParameterCalibration`を実行し、問題なく動作することを確認
- 今後のコード変更時に出力を比較できるよう、正常動作時の回転行列と並進ベクトルを実行結果コメントとして追加
- 関数の処理内容、引数、戻り値に変更なし

### `src/other/calcurateCamPose.py`

- `calcurateCamPose.py`を実行し、問題なく動作することを確認
- 今後のコード変更時に出力を比較できるよう、正常動作時のカメラ間距離の計算値と回転行列の差分を実行結果コメントとして追加
- 計算処理と出力処理に変更なし

### 動作確認

- `src/modules/myCameraCalibration.py`を実行し、エラーなく期待した回転行列と並進ベクトルが出力されることを確認
- `src/other/calcurateCamPose.py`を実行し、エラーなくカメラ間距離の計算値と回転行列の差分が出力されることを確認

## v5.0.0（2026-10-19）

### `src/`

- Pythonコードを`src/`配下へ移動し、用途別のパッケージとして再編
- 再利用モジュールを`src/modules/`、評価コードを`src/evaluation/`、デモ・可視化・データ生成・補助処理を`src/other/`へ分類
- 各ディレクトリへ`__init__.py`を追加し、Pythonパッケージとしてimportできる構成へ変更

### `src/modules/`

- `depthFromDefocus.py`、`eightPointAlgorithm.py`、`eight_point_pose.py`、`myCameraCalibration.py`、`triangulate3DHPE.py`を再利用モジュールとして移動
- `myCameraCalibration.py`の内部importを、パッケージimportとファイル直接実行の両方に対応
- `triangulate3DHPE.py`へ型エイリアス、型ヒント、docstring、入力検証、明確な例外処理を追加
- Panoptic Datasetのパス生成、キャリブレーション読み込み、カメラパラメータ取得を独立した関数へ分離
- カメラパラメータとMediaPipe関連オブジェクトを必要になるまで読み込まない遅延初期化へ変更
- 8点アルゴリズムの処理を`eight_point_pose.py`へ委譲する互換関数を追加
- 入力画像、出力動画、推定ランドマーク、一時画像の既定パスを`data/`配下へ変更
- `depthFromDefocus.py`内の最適化処理と`eightPointAlgorithm.py`は仮置きのため未完成

### `src/evaluation/`

- 精度、MPJPE、部分精度、処理時間を評価する7ファイルを集約
- 評価コードが参照する入力・出力パスを`data/`配下へ変更

### `src/other/`

- カメラ較正、デモ、可視化、データ生成、補助処理、バックアップ用の12ファイルを集約
- `calcurateCamPose.py`と`triangulate3DHPE_show_result.py`から`src/modules/triangulate3DHPE.py`を参照できるようにimportを変更
- ハードコードされていた入出力パスを`data/`配下の相対パスへ変更
- `depthFromDefocus`の入力型と出力shapeを確認する動作確認用の`test.py`を追加

### 動作確認

- `src/`内の全Pythonファイルの構文チェックに合格
- `src.modules`内の主要5モジュールのimportに合格
- `src/modules/depthFromDefocus.py`の全10テストケースに合格
- `src/modules/myCameraCalibration.py`のファイル直接実行とパッケージ実行に合格
- 評価コード2ファイルで`is not 0`に関する`SyntaxWarning`を確認したが、構文チェックは合格

## v4.0.0（2026-10-19）

### `depthFromDefocus.py`

- `depthFromDefocus`関数を実装
- `focalStack`が`FocalStack`型でない場合に`TypeError`を送出する入力検証を追加
- `initAIFImage`と`alternatingMinimization`を順に呼び出し、2次元の深度マップと全焦点画像を返す処理を追加
- 最適化処理で使用するハイパーパラメータ定数を追加
- `FocalStack`クラスを仮置きとして追加（未完成）
- `initAIFImage`関数と`alternatingMinimization`関数を、空の2次元配列を返す仮置きとして追加（未完成）
- 仮置き関数の出力契約、関数間の呼び出し順、引数と戻り値の受け渡しを確認するテストを追加
- 深度が0以上、画像値が0以上255以下であることを確認する不変条件テストを追加
- `FocalStack`以外の7種類の入力で`TypeError`が発生することを確認するテストを追加
- 全10ケースの概要、入力、期待条件、実際の出力、合否を日本語で表示するテスト実行処理を追加

### `eightPointAlgorithm.py`

- `eightPointAlgorithm`関数の仮置きを追加
- 3次単位行列を回転行列、`[1, 0, 0]`を単位並進ベクトルとして返す処理を追加（未完成）

### `myCameraCalibration.py`

- `myExtrinsicParameterCalibration`関数を実装
- 対応点、焦点スタック、内部パラメータの型とshapeを検証する処理を追加
- 対応点が8点以上あり、2つの入力で点数が一致することを検証する処理を追加
- `eightPointAlgorithm`、`depthFromDefocus`、`recoverRealScaleTranslation`を呼び出し、回転行列と並進ベクトルを返す処理を追加
- `recoverRealScaleTranslation`関数を、単位並進ベクトルのコピーを返す仮置きとして追加（未完成）
- 8組の対応点、焦点スタック、内部パラメータを入力する動作確認用コードを追加

### 動作確認

- `depthFromDefocus.py`の構文チェックに合格
- `depthFromDefocus.py`の全10テストケースに合格
- `eightPointAlgorithm.py`と`myCameraCalibration.py`のテストは未実行

## v3.0.0

### `triangulate3DHPE_bestmp_accuracy.py`

- 各フレームで最も信頼度の高いランドマークとデータセットのランドマーク間のMPJPEを計算する処理を追加
- 信頼度のしきい値を指定できる機能を追加
- データセット内にしきい値未満のランドマークが存在する場合、そのフレームを評価対象から除外する処理を追加

### `triangulate3DHPE_bestmp_accuracy_conf90_perframe.py`

- 信頼度のしきい値以上のランドマークを対象に、最も信頼度の高いランドマークとデータセットのランドマーク間のMPJPEを計算する処理を追加
- フレーム全体ではなく、しきい値未満のランドマークのみを評価対象から除外する処理を追加

### `compute_mpjpe.py`

- 身体全体のMPJPEを計算する処理を追加

### `compute_mpjpe_copy.py`

- MPJPE計算処理の作成を開始（未完成）

## v2.0.0

### `triangulate3DHPE_partial_accuracy.py`

- 各フレームについて、両手および両足のMPJPEを表示する機能を追加

### `triangulate3DHPE_mpdata.py`

- 各フレームおよび各視点から、ランドマークごとに最も信頼度の高いデータを選択する処理を追加
- 選択したランドマークを`best_landmarks.json`へ保存する処理を追加

### `triangulate3DHPE_data.py`

- 推定ランドマークデータの保存形式を変更
- `[x0, y0, z0, x1, ..., z32]`形式から、`{"0": [x0, y0, z0], "1": [x1, y1, z1], ..., "32": [x32, y32, z32]}`形式の辞書へ変更

## v1.0.0

### `triangulate3DHPE_data.py`

- 推定したランドマークを集約する処理を追加

### `triangulate3DHPE_show_result.py`

- フレームごとの3次元プロットを表示する処理を追加

### `triangulate3DHPEcompute_mpjpe.py`

- 正解ランドマークと推定ランドマーク間のMPJPEを計算する処理を追加

### `triangulate3DHPE_partial_accuracy.py`

- 正解データに含まれないランドマークの精度を評価する処理を追加（未完成）

## v0.2.0

### 動画生成

- 2本の動画から連結画像の動画を生成する処理を追加

## v0.1.0

### 画像出力

- アノテーションあり画像とアノテーションなし画像を保存する処理を追加
- `concatenation_images`関数を追加
  - 出力画像を保存して連結する処理を追加

### ファイル構成

- 関連ファイルを`related_files`ディレクトリへ集約

## v0.0.0

### カメラ・データ入力

- HD動画を撮影する処理を追加
- データセットの内部パラメータと外部パラメータを入力する処理を追加

### 3次元プロット

- 3次元プロットの初期表示を調整
- 3次元プロットを保存する処理を追加
