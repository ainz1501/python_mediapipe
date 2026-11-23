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

    // 準備したデータコストと平滑化重みを渡し、2つの戻り値を受け取る。
    const double smoothnessWeight = 0.5;
    auto [resultLabelMap, currentCost] =
        determineLabelsByAlphaExpansion(dataCost, smoothnessWeight);

    // 決定したラベルマップと最終総コストを表示する。
    std::cout << "labelMap:\n" << resultLabelMap << '\n';
    std::cout << "currentCost: " << currentCost << '\n';

    return 0;
}
