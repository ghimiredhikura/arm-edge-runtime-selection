#include "paddle_api.h"

#include <algorithm>
#include <memory>

using paddle::lite_api::CreatePaddlePredictor;
using paddle::lite_api::MobileConfig;
using paddle::lite_api::PaddlePredictor;

extern "C" {
void* fgcs_paddle_load(const char* model, int threads) {
    try {
        MobileConfig config;
        config.set_model_from_file(model);
        config.set_threads(threads);
        config.set_power_mode(paddle::lite_api::LITE_POWER_NO_BIND);
        auto predictor = CreatePaddlePredictor<MobileConfig>(config);
        if (!predictor) return nullptr;
        auto input = predictor->GetInput(0);
        input->Resize({1, 3, 224, 224});
        return new std::shared_ptr<PaddlePredictor>(std::move(predictor));
    } catch (...) {
        return nullptr;
    }
}

int fgcs_paddle_predict(void* handle, const float* image, float* output) {
    try {
        auto& engine = *static_cast<std::shared_ptr<PaddlePredictor>*>(handle);
        auto input = engine->GetInput(0);
        std::copy_n(image, 3 * 224 * 224, input->mutable_data<float>());
        engine->Run();
        auto result = engine->GetOutput(0);
        int64_t length = 1;
        for (auto dimension : result->shape()) length *= dimension;
        if (length != 1000) return 1;
        std::copy_n(result->data<float>(), 1000, output);
        return 0;
    } catch (...) {
        return 2;
    }
}
}
