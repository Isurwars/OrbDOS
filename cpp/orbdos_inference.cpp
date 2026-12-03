/**
 * @file orbdos_inference.cpp
 * @brief Material-agnostic C++ LibTorch inference engine for OrbDOS MLIP + LDOS models.
 */

#include <torch/script.h>
#include <torch/torch.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct OrbDOSOutputs {
    double energy = 0.0;                 // Total potential energy (eV)
    torch::Tensor forces;                // [N, 3] (eV/A)
    torch::Tensor stress;                // [3, 3] or [6] (eV/A^3)
    torch::Tensor ldos;                  // [N, M] (states/eV), optional
    torch::Tensor node_features;         // [N, D] latent embeddings
};

class OrbDOSEngine {
public:
    explicit OrbDOSEngine(const std::string& model_path, torch::Device device = torch::kCPU)
        : device_(device) {
        module_ = torch::jit::load(model_path, device_);
        module_.eval();
    }

    OrbDOSOutputs evaluate(
        const torch::Tensor& positions,
        const torch::Tensor& atomic_numbers,
        const torch::Tensor& cell,
        const torch::Tensor& pbc
    ) {
        torch::NoGradGuard no_grad;

        std::vector<torch::jit::IValue> inputs{
            positions.to(device_).to(torch::kFloat32),
            atomic_numbers.to(device_).to(torch::kInt64),
            cell.to(device_).to(torch::kFloat32),
            pbc.to(device_).to(torch::kBool),
        };

        auto output_ivalue = module_.forward(inputs);
        OrbDOSOutputs out;

        if (output_ivalue.isGenericDict()) {
            auto dict = output_ivalue.toGenericDict();
            if (dict.contains("energy")) out.energy = dict.at("energy").toTensor().item<double>();
            if (dict.contains("forces")) out.forces = dict.at("forces").toTensor().cpu();
            if (dict.contains("stress")) out.stress = dict.at("stress").toTensor().cpu();
            if (dict.contains("ldos")) out.ldos = dict.at("ldos").toTensor().cpu();
            if (dict.contains("node_features")) out.node_features = dict.at("node_features").toTensor().cpu();
        } else if (output_ivalue.isTuple()) {
            auto elems = output_ivalue.toTuple()->elements();
            if (!elems.empty()) out.energy = elems[0].toTensor().item<double>();
            if (elems.size() > 1) out.forces = elems[1].toTensor().cpu();
            if (elems.size() > 2) out.stress = elems[2].toTensor().cpu();
            if (elems.size() > 3) out.ldos = elems[3].toTensor().cpu();
            if (elems.size() > 4) out.node_features = elems[4].toTensor().cpu();
        }
        return out;
    }

private:
    torch::jit::script::Module module_;
    torch::Device device_;
};

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <exported_orbdos_model.pt>\n";
        return 1;
    }
    const std::string model_path = argv[1];
    torch::Device device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;

    try {
        OrbDOSEngine engine(model_path, device);

        // Minimal 2-atom Bismuth dimer test system (Z=83)
        auto positions = torch::tensor({{0.0f, 0.0f, 0.0f}, {3.07f, 0.0f, 0.0f}}, torch::kFloat32);
        auto atomic_numbers = torch::tensor({83, 83}, torch::kInt64);
        auto cell = torch::eye(3, torch::kFloat32) * 15.0f;
        auto pbc = torch::tensor({true, true, true}, torch::kBool);

        auto t0 = std::chrono::high_resolution_clock::now();
        OrbDOSOutputs res = engine.evaluate(positions, atomic_numbers, cell, pbc);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << std::fixed << std::setprecision(4)
                  << "Energy: " << res.energy << " eV\n"
                  << "Forces: " << res.forces.sizes() << "\n";
        if (res.ldos.defined()) {
            std::cout << "LDOS:   " << res.ldos.sizes() << "\n";
        }
        std::cout << "Elapsed: " << ms << " ms\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
