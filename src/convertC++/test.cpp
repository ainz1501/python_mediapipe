#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

int main() {
    // 幅方向の要素が連続するRowMajor形式で、(C, H, W) = (2, 2, 3)を用意する。
    Eigen::Tensor<double, 3, Eigen::RowMajor> input(2, 2, 3);
    input.setValues({
        {{1, 2, 3}, {4, 5, 6}},
        {{7, 8, 9}, {10, 11, 12}}
    });

    // HとWをまとめ、(C, H*W) = (2, 6)へreshapeする。
    const Eigen::array<Eigen::Index, 2> shape = {
        input.dimension(0), input.dimension(1) * input.dimension(2)
    };
    Eigen::Tensor<double, 2, Eigen::RowMajor> output = input.reshape(shape);

    // 変換前はチャネルごとに、高さ×幅の行列を表示する。
    std::cout << "変換前: (C, H, W) = (2, 2, 3)\n";
    for (Eigen::Index c = 0; c < input.dimension(0); ++c) {
        Eigen::Tensor<double, 2, Eigen::RowMajor> matrix = input.chip(c, 0);
        std::cout << "C=" << c << "（行: H、列: W）\n"
                  << matrix << "\n\n";
    }

    // 変換後は各行をチャネル、各列をy*W+xとする行列を表示する。
    std::cout << "変換後: (C, H*W) = (" << output.dimension(0)
              << ", " << output.dimension(1) << ")\n"
              << "行: C、列: y*W+x\n" << output << '\n';
    return 0;
}
