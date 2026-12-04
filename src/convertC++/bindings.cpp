#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/eigen/tensor.h>
#include <pybind11/stl.h>
#include "include/depthFromDefocus.hpp"

namespace py = pybind11;

PYBIND11_MODULE(dfd_cpp, m) {
    m.doc() = "Depth from DefocusのC++実装";
    // 処理フロー 1: Eigen行列・TensorとSTLの変換ヘッダを読み込む（ファイル上部）。
    // 処理フロー 2: FocalStackのコンストラクタ・プロパティ・メソッドを登録する。
    py::class_<dfd::FocalStack>(m, "FocalStack")
        .def(py::init<const Eigen::Tensor<double, 4>&, double, const Eigen::VectorXd&, double, double>(),
             py::arg("img"), py::arg("focalLength"), py::arg("focusDistance"),
             py::arg("apertureDiameter"), py::arg("pixelSize"))
        .def_readwrite("img", &dfd::FocalStack::img)
        .def_readwrite("allImg", &dfd::FocalStack::allImg)
        .def_readwrite("focalLength", &dfd::FocalStack::focalLength)
        .def_readwrite("focusDistance", &dfd::FocalStack::focusDistance)
        .def_readwrite("apertureDiameter", &dfd::FocalStack::apertureDiameter)
        .def_readwrite("pixelSize", &dfd::FocalStack::pixelSize)
        .def_readwrite("imageHeight", &dfd::FocalStack::imageHeight)
        .def_readwrite("imageWidth", &dfd::FocalStack::imageWidth)
        .def("makeAllImage", &dfd::FocalStack::makeAllImage)
        .def("getFlattenedImage", &dfd::FocalStack::getFlattenedImage, py::arg("imageIndex"));

    // 処理フロー 3: DfD直下の全自由関数を引数名・既定引数付きで登録する。
    m.def("_makeGaussianWeight", &dfd::_makeGaussianWeight,
          py::arg("mu"));
    m.def("_calcGaussianWeightedSharpness", &dfd::_calcGaussianWeightedSharpness,
          py::arg("pixelGradientStrength"),
          py::arg("mu") = dfd::DfDDefaults::mu);
    m.def("_calcPixelGradientStrength", &dfd::_calcPixelGradientStrength,
          py::arg("normalizedImage"));
    m.def("_calcDataCost", &dfd::_calcDataCost,
          py::arg("focalStack"));
    m.def("_calcTotalCost", &dfd::_calcTotalCost,
          py::arg("dataCost"),
          py::arg("labelMap"),
          py::arg("smoothnessWeight"));
    m.def("_determineLabelsByAlphaExpansion", &dfd::_determineLabelsByAlphaExpansion,
          py::arg("dataCost"),
          py::arg("smoothnessWeight"));
    m.def("_initAIFImage", &dfd::_initAIFImage,
          py::arg("focalStack"),
          py::arg("smoothnessWeight") = dfd::DfDDefaults::smoothnessWeight);
    m.def("_calcMSE", &dfd::_calcMSE,
          py::arg("blurStack"),
          py::arg("allImg"));
    m.def("_calcBlurPixel", &dfd::_calcBlurPixel,
          py::arg("AIFImage"),
          py::arg("blurKernel"),
          py::arg("x"),
          py::arg("y"));
    m.def("_makeGaussianBlurKernel", &dfd::_makeGaussianBlurKernel,
          py::arg("depth"),
          py::arg("focalLength"),
          py::arg("focusDistance"),
          py::arg("apertureDiameter"),
          py::arg("pixelSize"),
          py::arg("maxKernelSize") = dfd::DfDDefaults::maxKernelSize,
          py::arg("minBlurRadius") = dfd::DfDDefaults::minBlurRadius);
    m.def("_gridSearch", &dfd::_gridSearch,
          py::arg("AIFImage"),
          py::arg("focalStack"),
          py::arg("y"),
          py::arg("x"),
          py::arg("maxKernelSize") = dfd::DfDDefaults::maxKernelSize,
          py::arg("near") = dfd::DfDDefaults::nearDepth,
          py::arg("far") = dfd::DfDDefaults::farDepth,
          py::arg("SamplingNum") = dfd::DfDDefaults::depthSamplingNum);
    m.def("_calcDepthMSE", &dfd::_calcDepthMSE,
          py::arg("depth"),
          py::arg("AIFImage"),
          py::arg("focalStack"),
          py::arg("y"),
          py::arg("x"));
    m.def("_goldenSectionSearch", &dfd::_goldenSectionSearch,
          py::arg("optNear"),
          py::arg("optFar"),
          py::arg("AIFImage"),
          py::arg("focalStack"),
          py::arg("y"),
          py::arg("x"),
          py::arg("maxIteretionLim") = dfd::DfDDefaults::goldenSectionMaxIteration,
          py::arg("comvergenceTolerance") = dfd::DfDDefaults::goldenSectionTolerance);
    m.def("_optimizeDepthMap", &dfd::_optimizeDepthMap,
          py::arg("AIFImage"),
          py::arg("focalStack"));
    m.def("_makeGaussianFullKernel", &dfd::_makeGaussianFullKernel,
          py::arg("depthMap"),
          py::arg("focalStack"),
          py::arg("maxKernelSize") = dfd::DfDDefaults::maxKernelSize);
    m.def("_calcFISTAUpdate", &dfd::_calcFISTAUpdate,
          py::arg("y"),
          py::arg("A"),
          py::arg("J"),
          py::arg("stepSize"));
    m.def("_calcLipschitz", &dfd::_calcLipschitz,
          py::arg("gaussianFullKernel"),
          py::arg("powerIterationTimes"));
    m.def("_FISTA", &dfd::_FISTA,
          py::arg("J"),
          py::arg("I"),
          py::arg("A"),
          py::arg("L"),
          py::arg("iterationTimes"),
          py::arg("iterationMagnification"));
    m.def("_optimizeAIFImage", &dfd::_optimizeAIFImage,
          py::arg("gaussianFullKernel"),
          py::arg("focalStack"),
          py::arg("AIFImage"),
          py::arg("iterationTimes"));
    m.def("_alternatingMinimization", &dfd::_alternatingMinimization,
          py::arg("initialAIFImage"),
          py::arg("focalStack"));
    m.def("depthFromDefocus", &dfd::depthFromDefocus,
          py::arg("focalStack"));

    // 処理フロー 4: Input/Outputを作成し、Inputの全関数を登録する。
    auto input = m.def_submodule("Input", "入力データの読み込み・生成");
    m.def_submodule("Output", "出力用の名前空間");
    input.def("loadImagesFromDirectory", &dfd::Input::loadImagesFromDirectory,
          py::arg("directoryPath"),
          py::arg("extension"));
    input.def("loadOpticalParametersFromDirectory", &dfd::Input::loadOpticalParametersFromDirectory,
          py::arg("directoryPath"));
    input.def("makeVirtualFocalStackImages", &dfd::Input::makeVirtualFocalStackImages,
          py::arg("AIFImage"),
          py::arg("trueDepthMap"),
          py::arg("focalLength"),
          py::arg("focusDistance"),
          py::arg("apertureDiameter"),
          py::arg("pixelSize"),
          py::arg("kernelSize"));
}
