#include "include/depthFromDefocus.hpp"
#include <string>

int main() {
    // 入力準備: 現在の深度マップをそのまま使用する（単位m）。
    Eigen::MatrixXd depthMap(3, 3);
    depthMap << 1, 2, 3,
                3.5, 1.5, 2.5,
                2, 3, 0.1;

    // 入力準備: RGB・チャネル優先の(3,3,3)画像。上から赤・緑・青の行。
    Eigen::Tensor<double, 3> AIFImage(3, 3, 3);
    AIFImage.setValues({
        {{255, 255, 255}, {0, 0, 0}, {0, 0, 0}},  // C=0: R
        {{0, 0, 0}, {255, 255, 255}, {0, 0, 0}},  // C=1: G
        {{0, 0, 0}, {0, 0, 0}, {255, 255, 255}}   // C=2: B
    });

    // 保存条件: 深度の表示範囲を1〜3mに設定する。
    DfD::DfDDefaults::nearDepth = 1.0;
    DfD::DfDDefaults::farDepth = 3.0;
    const std::string directoryPath = "data/outputs/saveDepthFromDefocusImages";

    // 実関数へ直接渡し、AIF画像と深度カラー画像のPNGを連番で保存する。
    DfD::Output::saveDepthFromDefocusImages(depthMap, AIFImage, directoryPath);
    return 0;
}
