# ファイルの命名規則
`evaluate<評価対象><評価指標・内容>by<変化させる条件>`
<評価対象>
- `DepthFromDefocus`
- `EightPointAlgorithm`
- `myCameraCalibration`

<評価指標・内容>
- `Accuracy`: 精度
- `Runtime`: 実行時間

<変化させる条件>
- `FocalStackNum`: 焦点スタックの枚数
- `ObjectDepth`: 物体の設置深度

# 配置ファイル名
指定されたコードを保存するディレクトリは以下の通り
`src/evaluation/<名前>.py`
以下の<名前>の部分にプロンプトにて作成を指定されたファイル名を入れる
