# システムの関数ツリー

## 対象・読み方

`FuncSpecs`の仕様書に記載されたカメラ外部パラメータ較正とDepth from Defocusの関数構成を示す。仕様書にない姿勢推定全体の呼び出し関係は補完しない。

- 親は呼び出し元、子はその親から直接呼び出す関数を表す。継承関係やデータの受け渡し先ではない。
- 兄弟は原則として仕様書の処理順に並べる。ループ回数や条件分岐は省略する。
- `[本体あり]`は処理コードが存在することを示す。子関数が仮置きの場合、親もアルゴリズム全体の完成を意味しない。
- `[仮置き]`は関数定義のみ存在し、本来の計算が未実装である。
- `[未作成]`は仕様書に登場するが、対応する配置先モジュールに関数定義がない。
- 同じ関数を複数の親から呼ぶ場合は、それぞれの位置へ再掲する。外部ライブラリ、入力検証用の非公開補助関数、テスト用関数は省略する。

実装状態は2026-10-30時点の`src/modules/myCameraCalibration.py`、`src/modules/eightPointAlgorithm.py`、`src/modules/depthFromDefocus.py`との照合結果である。未作成部分の枝は仕様上の予定であり、現在のコードが実際に呼び出していることを示すものではない。

optimizeDepthMap()とその直下の探索2関数は本体あり。2026-11-09にcalcDepthMSE()も実装し、実MSEによる左右の選択・3回反復・上限停止まで数値確認する。実画像の深度精度は未評価。

## 関数の親子関係

```text
myExtrinsicParameterCalibration() [本体あり]
├── eightPointAlgorithm() [仮置き]
│   ├── estimateEssentialMatrix() [未作成]
│   ├── estimateCandidateExrinsicParameter() [未作成]
│   └── chackCheirality() [未作成]
├── depthFromDefocus() [コンバート済]
│   ├── initAIFImage() [コンバート済]
│   │   ├── calcDataCost() [コンバート済]
│   │   │   ├── calcPixelGradientStrength() [コンバート済]
│   │   │   └── calcGaussianWeightedSharpness() [コンバート済]
│   │   │       └── _makeGaussianWeight() [コンバート済]
│   │   └── determineLabelsByAlphaExpansion() [コンバート済]
│   │       └── calcTotalCost() [コンバート済]
│   └── alternatingMinimization() [コンバート済「]
│       ├── optimizeDepthMap() [コンバート済]
│       │   ├── gridSearch() [コンバート済]
│       │   │   ├── makeGaussianBlurKernel() [コンバート済]
│       │   │   ├── calcBlurPixel() [コンバート済]
│       │   │   └── calcMSE() [コンバート済]
│       │   └── goldenSectionSearch() [コンバート済]
│       │       └── calcDepthMSE() [コンバート済]
│       │           ├── makeGaussianBlurKernel() [コンバート済]
│       │           ├── calcBlurPixel() [コンバート済]
│       │           └── calcMSE() [コンバート済]
│       ├── makeGaussianFullKernel() [コンバート済]
│       │   └── makeGaussianBlurKernel() [コンバート済]
│       ├── optimizeAIFImage() [コンバート済]
│       │   ├── calcLipschitz() [コンバート済]
│       │   └── FISTA() [コンバート済]
│       │       └── calcFISTAUpdate() [コンバート済]
│       └── calcMSE() [コンバート済]
└── recoverRealScaleTranslation() [仮置き]
```

gridSearch()とcalcDepthMSE()は既存の局所カーネル生成・画素計算・MSE計算を呼び出す。makeGaussianBlurKernel()はoptimizeAIFImage.mdの巨大行列生成と同名だが契約が異なり、同一の公開関数として統一済みという意味ではない。未確定のcalcBlurRadius()やGaussianPSF()の呼び出しは補完しない。

## 独自クラスのメソッド

`FocalStack`は較正関数やDepth from Defocusの入力として使用するクラスであり、上記の関数ツリーとは分けて示す。

```text
FocalStack [クラス]
└── __init__() [コンバート済]
    └── makeAllImage() [コンバート済]
        └── getFlattenedImage() [コンバート済]
```

このツリーは初期化時の呼び出し関係を表す。`makeAllImage()`と`getFlattenedImage()`は、いずれも`FocalStack`に所属するメソッドであり、入れ子に定義した関数ではない。

## 配置先と仕様書

配置先のbasenameは`src/modules/`配下を表す。未作成の補助関数は、専用仕様書がない場合も親の仕様書内で説明されている。

|対象|配置ファイル|参照する仕様書|
|---|---|---|
|myExtrinsicParameterCalibration()、recoverRealScaleTranslation()|myCameraCalibration.py|[myExtrinsicParamterCalibration.md](myExtrinsicParamterCalibration.md)|
|eightPointAlgorithm()とその子関数|eightPointAlgorithm.py|[eightPointAlgorithm.md](eightPointAlgorithm.md)|
|depthFromDefocus()|depthFromDefocus.py|[depthFromDefocus.md](depthFromDefocus.md)|
|initAIFImage()|depthFromDefocus.py|[initAIFImage.md](initAIFImage.md)|
|calcDataCost()|depthFromDefocus.py|[calcDataCost.md](calcDataCost.md)|
|calcPixelGradientStrength()|depthFromDefocus.py|[calcPixelGradientStrength.md](calcPixelGradientStrength.md)|
|calcGaussianWeightedSharpness()|depthFromDefocus.py|[calcGaussianWeightedSharpness.md](calcGaussianWeightedSharpness.md)|
|_makeGaussianWeight()|depthFromDefocus.py|[_makeGaussianWeight.md](_makeGaussianWeight.md)|
|determineLabelsByAlphaExpansion()|depthFromDefocus.py|[determineLabelsByAlphaExpansion.md](determineLabelsByAlphaExpansion.md)|
|calcTotalCost()|depthFromDefocus.py|[calcTotalCost.md](calcTotalCost.md)|
|alternatingMinimization()|depthFromDefocus.py|[alternatingMinimization.md](alternatingMinimization.md)|
|makeGaussianFullKernel()|depthFromDefocus.py|[makeGaussianFullKernel.md](makeGaussianFullKernel.md)|
|calcMSE()|depthFromDefocus.py|[calcMSE.md](calcMSE.md)|
|optimizeDepthMap()|depthFromDefocus.py|[optimizeDepthMap.md](optimizeDepthMap.md)|
|goldenSectionSearch()|depthFromDefocus.py|[goldenSectionSearch.md](goldenSectionSearch.md)|
|calcDepthMSE()|depthFromDefocus.py|[calcDepthMSE.md](calcDepthMSE.md)|
|gridSearch()|depthFromDefocus.py|[gridSearch.md](gridSearch.md)|
|calcBlurPixel()|depthFromDefocus.py|[calcBlurPixel.md](calcBlurPixel.md)|
|局所版makeGaussianBlurKernel()|depthFromDefocus.py|[makeGaussianBlurKernel.md](makeGaussianBlurKernel.md)|
|optimizeAIFImage()|depthFromDefocus.py|[optimizeAIFImage.md](optimizeAIFImage.md)|
|FISTA()|depthFromDefocus.py|[FISTA.md](FISTA.md)|
|calcFISTAUpdate()|depthFromDefocus.py|[calcFISTAUpdate.md](calcFISTAUpdate.md)。チャネル別の勾配・近接演算|
|calcLipschitz()|depthFromDefocus.py|[calcLipschitz.md](calcLipschitz.md)|
|GaussianPSF()|未確定（配置先の明示なし）|[optimizeDepthMap.md](optimizeDepthMap.md)、[optimizeAIFImage.md](optimizeAIFImage.md)|
|FocalStackのメソッド|depthFromDefocus.py|[myUniqueClass.md](myUniqueClass.md)|

## 仕様書内の表記差

- `estimateCandidateExrinsicParameter()`と`chackCheirality()`は`eightPointAlgorithm.md`の綴りをそのまま使用した。ここでは公開名を独自に修正しない。
- `optimizeDepthMap.md`の旧参考内容には`goldSectionSearch`も残るが、公開関数と専用仕様書の正式名は`goldenSectionSearch()`へ統一した。
- `bFinishUpdate()`は`alternatingMinimization.md`の旧参考内容に残る終了判定案である。現在の主処理フローは`calcMSE()`の戻り値で親関数が終了を判定するため、旧案を現在のツリーへ含めない。
- 古い参考ツリーの較正関数配置先は`triangulate3DHPE`となっているが、現在の較正仕様と配置済みコードに合わせて`myCameraCalibration.py`を使用した。

## 更新時の確認

- 関数を追加・削除、または呼び出し元を変更した場合は、対応する仕様書と本ツリーを合わせて更新する。
- 仮置きを本実装へ置き換えた場合は、処理コードを確認したうえで実装状態を更新する。
- 未確定の呼び出しや関数名を、実装済み・確定済みの関係として追加しない。
