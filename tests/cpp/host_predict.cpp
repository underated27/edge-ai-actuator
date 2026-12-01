// Host verifier only; kept outside the Arduino sketch directory.
#include <model.h>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    using namespace actuator_model;
    if (argc == 2 && std::string(argv[1]) == "--info") {
        std::cout << "{\"model_table_bytes\":" << kModelTableBytes
                  << ",\"node_bytes\":" << sizeof(Node) << "}" << std::endl;
        return 0;
    }
    std::cout << std::setprecision(17);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream stream(line);
        float features[kFeatureCount];
        std::string token;
        for (std::size_t i = 0; i < kFeatureCount; ++i) {
            if (!(stream >> token)) return 2;
            char* end = nullptr;
            features[i] = std::strtof(token.c_str(), &end);
            if (end == token.c_str() || *end != '\0') return 2;
        }
        if (stream >> token) return 2;
        double probabilities[kClassCount];
        const int predicted = predict(features, kFeatureCount);
        predict_proba(features, kFeatureCount, probabilities);
        std::cout << predicted;
        for (std::size_t c = 0; c < kClassCount; ++c) std::cout << ' ' << probabilities[c];
        for (std::size_t t = 0; t < kTreeCount; ++t)
            std::cout << ' ' << (predicted < 0 ? -1 : leaf_node(t, features));
        std::cout << '\n';
    }
    return 0;
}
