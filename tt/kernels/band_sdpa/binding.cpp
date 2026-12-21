#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/mesh_device.hpp>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include <nanobind/nanobind.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/string.h>
#include "ttnn/operations/transformer/sdpa/device/sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa_decode/device/sdpa_decode_device_operation.hpp"
namespace nb=nanobind;
NB_MODULE(ink_cut,m) {
    // The first N complete batches of an interleaved tiled tensor occupy
    // the first N groups of pages. Share its storage and retain the parent
    // through TT-Metal's view. Never change a tile, a stride or an address.
    m.def("draft_prefix_view", [](const ttnn::Tensor& input, uint32_t n) {
        const auto& old = input.logical_shape();
        if (input.layout() != tt::tt_metal::Layout::TILE || input.is_sharded() ||
            old.rank() != 4 || n == 0 || n > old[0] ||
            old[2] % 32 || old[3] % 32 || input.padded_shape() != old) {
            throw std::invalid_argument("Expected leading batches of a whole-tile interleaved draft tensor");
        }
        const tt::tt_metal::Shape shape({n, old[1], old[2], old[3]});
        return tt::tt_metal::view(input, shape, shape);
    });
    // Preserve the identity and geometry of every live allocation. The
    // general-purpose TTNN report visits every page of every weight tensor
    // to count pages by bank. A trace guard only needs the buffer ranges.
    m.def("allocation_signature", [](tt::tt_metal::distributed::MeshDevice* device) {
        using Item = std::array<std::uint64_t, 6>;
        const auto buffers = device->allocator()->get_allocated_buffers();
        std::vector<Item> items;
        items.reserve(buffers.size());
        for (const auto* b : buffers) {
            if (b->buffer_type() == tt::tt_metal::BufferType::TRACE) continue;
            items.push_back(Item{
                static_cast<std::uint64_t>(b->buffer_type()), b->address(),
                static_cast<std::uint64_t>(b->buffer_layout()), b->num_pages(),
                b->page_size(), b->aligned_size_per_bank()});
        }
        std::sort(items.begin(), items.end());
        return nb::bytes(reinterpret_cast<const char*>(items.data()), items.size() * sizeof(Item));
    }, nb::arg("device").none(false));

    m.def("descriptor", [](const ttnn::Tensor& q,const ttnn::Tensor& k,const ttnn::Tensor& v,
        const ttnn::Tensor& band, ttnn::Tensor& output,const ttnn::operations::transformer::SDPAProgramConfig& cfg,
        const ttnn::DeviceComputeKernelConfig& ck, uint32_t offset, uint32_t dummy,uint32_t window,const std::string& reader,const std::string& compute, uint32_t pages) {
        ttnn::prim::SDPAParams p{.scale=1.0f,.output_mem_config=output.memory_config(),.program_config=cfg,
            .is_causal=false,.compute_kernel_config=ck};
        ttnn::prim::SDPAInputs in{.q=q,.k=k,.v=v,.attn_mask=band};
        auto desc=ttnn::prim::SDPAOperation::SDPAProgramFactory::create_descriptor(p,in,output);
        for(auto& ker:desc.kernels) {
            if(ker.kernel_source.find("reader_interleaved.cpp")!=std::string::npos) ker.kernel_source=reader;
            else if(ker.kernel_source.find("compute/sdpa.cpp")!=std::string::npos) ker.kernel_source=compute;
            else continue;
            const char* skip = std::getenv("INKLING_ZERO_FAR_MASK");
            ker.defines.emplace_back("INK_ZERO_FAR", skip && std::string_view(skip) == "1" ? "1" : "0");
            ker.defines.emplace_back("INK_CACHE_PAGES",std::to_string(pages));
            ker.defines.emplace_back("INK_CUT_HEADS",std::to_string(band.logical_shape()[1]));
            ker.defines.emplace_back("INK_BAND_TILES",std::to_string(band.logical_shape()[-1]/32));
            ker.defines.emplace_back("INK_DUMMY_TILES",std::to_string(dummy/32));
            ker.defines.emplace_back("INK_WINDOW",std::to_string(window/32));
            ker.defines.emplace_back("INK_OFFSET_ARG",std::to_string(ker.common_runtime_args.size()));
            ker.common_runtime_args.emplace_back(offset/32);
        }
        return desc;
    });
    auto assign_heads = [](tt::tt_metal::ProgramDescriptor& desc, uint32_t first_head,
                           uint32_t heads, uint32_t chunks, uint32_t total_heads,
                           uint32_t q_rows, uint32_t k_rows, uint32_t history) {
        // The stock non-causal schedule numbers the query chunks by
        // batch, head and row. Keep Q, K, V and output addresses intact.
        // This invocation owns only the indicated contiguous set of heads.
        if (!heads || !chunks || first_head%heads || first_head+heads>total_heads ||
            desc.kernels.size()!=3) throw std::invalid_argument("Invalid band head range");
        const auto workers=desc.kernels.front().runtime_args.size();
        if (!workers) throw std::invalid_argument("Missing SDPA workers");
        const uint32_t jobs = heads * chunks;
        std::vector<uint32_t> cuts(workers+1, 0);
        if (!q_rows || !k_rows) {
            for (size_t i=0; i<=workers; ++i)
                cuts[i] = i*(jobs/workers) + std::min<size_t>(i, jobs%workers);
        } else {
            // A late query on a global visit sees more KV blocks. Keep each
            // worker's tasks contiguous, but minimize the heaviest worker's
            // block count. Allow one fixed issue slot per query task.
            std::vector<uint32_t> cost(jobs);
            uint32_t lo = 0, hi = 0;
            for (uint32_t j=0; j<jobs; ++j) {
                cost[j] = 1 + (history + (1+j%chunks)*q_rows + k_rows-1)/k_rows;
                hi += cost[j];
                lo = std::max(lo, cost[j]);
            }
            while (lo < hi) {
                const uint32_t bound = lo+(hi-lo)/2;
                uint32_t sum = 0, blocks = 1;
                for (auto w : cost) {
                    if (sum+w > bound) { ++blocks; sum=0; }
                    sum += w;
                }
                if (blocks>workers) lo=bound+1;
                else hi=bound;
            }
            uint32_t j=0;
            for (size_t i=0; i<workers; ++i) {
                uint32_t sum=0;
                while (j<jobs && sum+cost[j]<=lo) {
                    if (j>cuts[i] && jobs-j<=workers-i-1) break;
                    sum+=cost[j++];
                }
                cuts[i+1] = j;
            }
            if (j!=jobs) throw std::logic_error("Unassigned SDPA query block");
        }
        for (auto& ker : desc.kernels) {
            const bool read=ker.kernel_source.find("reader.cpp")!=std::string::npos;
            const bool write=ker.kernel_source.find("writer_interleaved.cpp")!=std::string::npos;
            const size_t index=read?22:(write?7:4);
            const size_t width=read?28:(write?13:6);
            if (ker.runtime_args.size()!=workers) throw std::invalid_argument("Mismatched worker count");
            for (size_t i=0; i<workers; ++i) {
                auto& args=ker.runtime_args[i].second;
                if (args.size()!=width) throw std::invalid_argument("Unexpected non-causal SDPA ABI");
                if (read) {
                    // The original forwarding graph described a different
                    // head interval. Read all K/V blocks independently.
                    args[10]=0;
                    args[11]=0;
                    args[12]=0;
                }
                args[index]=first_head*chunks+cuts[i];
                args[index+1]=cuts[i+1]-cuts[i];
            }
        }
    };
    m.def("head_range", [assign_heads](tt::tt_metal::ProgramDescriptor& desc, uint32_t first_head,
                                       uint32_t heads, uint32_t chunks, uint32_t total_heads) {
        assign_heads(desc, first_head, heads, chunks, total_heads, 0, 0, 0);
    });
    m.def("global_head_range", assign_heads);
    m.def("position_bounded_decode", [](const ttnn::Tensor& q, const ttnn::Tensor& k, const ttnn::Tensor& v,
        const ttnn::Tensor& position, const ttnn::Tensor& pages, const ttnn::Tensor& mask, const ttnn::Tensor& sink,
        ttnn::Tensor& output, const ttnn::operations::transformer::SDPAProgramConfig& config,
        const ttnn::DeviceComputeKernelConfig& ck, float scale, const std::string& directory, bool wide_partials, uint32_t relative_extent) {
        using Op = ttnn::prim::SdpaDecodeDeviceOperation;
        Op::operation_attributes_t attributes{.is_causal=false, .paged_attention=true, .scale=scale,
            .output_mem_config=output.memory_config(), .program_config=config, .compute_kernel_config=ck,
            .k_chunk_size=static_cast<uint32_t>(config.k_chunk_size)};
        Op::tensor_args_t inputs{.q=q, .k=k, .v=v, .cur_pos_tensor=position, .page_table_tensor=pages,
            .attn_mask=mask, .attention_sink=sink};
        if (relative_extent != 0) {
            const auto mask_shape = mask.logical_shape();
            if (relative_extent % 32 || mask_shape.rank() != 4 || mask_shape[0] != 1 || mask_shape[1] != 1
                || mask_shape[2] != 24 || mask_shape[3] < relative_extent + 64
                || mask.dtype() != ttnn::DataType::BFLOAT16 || pages.logical_shape()[0] != 1
                || k.logical_shape()[2] != 64) {
                throw std::invalid_argument("Invalid single-row compact global relative mask");
            }
        }
        Op::validate_on_program_cache_miss(attributes, inputs);
        auto descriptor = Op::create_descriptor(attributes, inputs, output);
        if (wide_partials) {
            // Keep the inter-worker O, M and L transfer buffers at the same tile size.
            // Q/K/V, explicit mask, sink, per-chunk scores and final output retain their input formats.
            for (auto& cb : descriptor.cbs) {
                if (cb.format_descriptors.empty()) continue;
                auto& format = cb.format_descriptors[0];
                const auto index = format.buffer_index;
                const bool partial = index == 4 || index == 6 || index == 7 || (index >= 16 && index <= 19)
                    || (index >= 21 && index <= 31 && index != 24);
                if (!partial) continue;
                if (cb.format_descriptors.size() != 1 || format.data_format != tt::DataFormat::Float16_b
                    || format.page_size != 2048 || cb.buffer || cb.tensor) {
                    throw std::runtime_error("Unexpected SDPA partial buffer layout at " + std::to_string(index));
                }
                format.data_format = tt::DataFormat::Float32;
                format.page_size *= 2;
                cb.total_size *= 2;
            }
        }
        for (auto& kernel : descriptor.kernels) {
            const auto filename = kernel.kernel_source.substr(kernel.kernel_source.find_last_of('/') + 1);
            if (filename != "reader_decode_all.cpp" && filename != "writer_decode_all.cpp" &&
                filename != "sdpa_flash_decode.cpp") {
                throw std::runtime_error("Unexpected paged decode kernel " + filename);
            }
            kernel.kernel_source = directory + "/" + filename;
            if (relative_extent && filename == "reader_decode_all.cpp")
                kernel.defines.emplace_back("INKLING_RELATIVE_EXTENT_TILES", std::to_string(relative_extent / 32));
            if (wide_partials) kernel.defines.emplace_back("INKLING_WIDE_PARTIALS", "1");
        }
        return descriptor;
    });
}
