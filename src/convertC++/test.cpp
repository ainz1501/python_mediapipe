#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 2ラベル分のデータコスト: (K, H, W) = (2, 3, 3)。
    Eigen::Tensor<double, 3> dataCost(2, 3, 3);
    dataCost.setValues({
        {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
        {{9, 8, 7}, {6, 5, 4}, {3, 2, 1}}
    });

    // 各画素へ割り当てるラベル: (H, W) = (3, 3)、要素は0または1。
    Eigen::MatrixXi labelMap(3, 3);
    labelMap << 0, 1, 0,
                1, 0, 1,
                0, 1, 0;

    // 準備した入力と平滑化重みを渡し、3つの戻り値を受け取る。
    const double smoothnessWeight = 0.04;
    auto [totalCost, dataTerm, smoothnessTerm] =
        calcTotalCost(dataCost, labelMap, smoothnessWeight);

    // 総コスト、データ項、重み付け前の平滑化項を表示する。
    std::cout << "totalCost: " << totalCost << '\n';
    std::cout << "dataTerm: " << dataTerm << '\n';
    std::cout << "smoothnessTerm（重み付け前）: " << smoothnessTerm << '\n';

    return 0;
}
