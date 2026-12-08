// Benchmark binding for the same tokenizer index and JSON matcher used by the CUDA server.
#include "text/structured_output.h"
#include "text/tokenizer.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>

namespace py = pybind11;
using namespace qwengine::text;

class Matcher {
public:
    Matcher(std::shared_ptr<const VocabIndex> vocab, const std::optional<std::string>& schema, bool reasoning)
        : words_(vocab->mask_words()),
          matcher_(vocab, schema ? CompiledSchema::from_json_schema(*schema)
                                : CompiledSchema::from_json_object(), reasoning) {}

    py::array_t<std::uint32_t> mask() const {
        py::array_t<std::uint32_t> bits(words_);
        if (!matcher_.fill_token_mask(bits.mutable_data(), words_)) {
            throw std::runtime_error("Schema has no allowed next token");
        }
        return bits;
    }

    bool waiting() const { return matcher_.phase() == StructuredOutputMatcher::Phase::WaitingForThinkClose; }
    bool finished() const { return matcher_.phase() == StructuredOutputMatcher::Phase::Finished; }

    void advance(int id) {
        if (!matcher_.advance_token(id)) throw std::runtime_error("Sampled a disallowed token");
    }

private:
    std::size_t words_;
    StructuredOutputMatcher matcher_;
};

class Vocabulary {
public:
    Vocabulary(const std::string& tokens, const std::string& config, const std::string& generation) {
        auto tokenizer = std::make_shared<Tokenizer>(TokenizerResources{tokens, config, generation});
        index_ = VocabIndex::build(tokenizer, tokenizer->default_stop_token_ids());
    }
    Matcher compile(const std::optional<std::string>& schema, bool reasoning) const {
        return Matcher(index_, schema, reasoning);
    }

private:
    std::shared_ptr<const VocabIndex> index_;
};

PYBIND11_MODULE(qwbench_schema, m) {
    py::class_<Vocabulary>(m, "Vocabulary")
        .def(py::init<const std::string&, const std::string&, const std::string&>())
        .def("compile", &Vocabulary::compile, py::arg("schema"), py::arg("reasoning") = false);
    py::class_<Matcher>(m, "Matcher")
        .def("mask", &Matcher::mask)
        .def("advance", &Matcher::advance)
        .def_property_readonly("waiting", &Matcher::waiting)
        .def_property_readonly("finished", &Matcher::finished);
}
