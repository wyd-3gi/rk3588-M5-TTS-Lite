#pragma once
// SPDX-License-Identifier: AGPL-3.0-only
// Embedding runner using the same resident FP16 MM and KV APIs as M5-TTS-Lite.
// Qwen3 Q/K RMSNorm and the vocabulary projection are retained for Hojo V2.
#include "rk_npu_mm_tune.h"
#include "rk_npu_w4a8.h"
#include "rk_npu_attention_f16.h"
#include <arm_neon.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <tuple>
#include <cstdlib>

using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
static void checked(int code,const char* operation) {
    if(code) throw std::runtime_error(std::string(operation)+" failed "+std::to_string(code));
}
template<class T> static std::vector<T> load(std::istream& file,size_t count) {
    std::vector<T> out(count);
    if(!file.read(reinterpret_cast<char*>(out.data()),count*sizeof(T)))
        throw std::runtime_error("Truncated weight/input file");
    return out;
}
static void read_exact(std::istream& file,void* data,size_t bytes) {
    if(!file.read(reinterpret_cast<char*>(data),bytes)) throw std::runtime_error("Incomplete input packet");
}
struct Device {
    rk_npu_ctx* context=nullptr;
    rk_npu_iommu_domain* domain=nullptr;
    Device() {
        context=rk_npu_open(nullptr);
        if(!context) throw std::runtime_error("Cannot open RKNPU");
        domain=rk_npu_iommu_domain_create(context,15);
        if(!domain) {rk_npu_close(context);context=nullptr;throw std::runtime_error("Cannot create IOMMU domain 15");}
    }
    ~Device() {if(domain)rk_npu_iommu_domain_free(domain);if(context)rk_npu_close(context);}
};
struct CalibrationCapture {
    static constexpr size_t limit = 256;
    std::vector<float> samples;
    uint64_t seen = 0;
    uint64_t state = 42;

    void add(const std::vector<float>& input, int width, int rows) {
        for (int row = 0; row < rows; ++row) {
            const auto* source = input.data() + size_t(row) * width;
            if (++seen <= limit) {
                samples.insert(samples.end(), source, source + width);
            } else {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                const uint64_t target = (state >> 16) % seen;
                if (target < limit) std::copy_n(source, width, samples.data() + target * width);
            }
        }
    }

    void write(const std::string& path, int width) const {
        std::ofstream file(path, std::ios::binary);
        const uint32_t shape[] = {uint32_t(width), uint32_t(samples.size() / width)};
        file.write(reinterpret_cast<const char*>(shape), sizeof(shape));
        file.write(reinterpret_cast<const char*>(samples.data()), samples.size() * sizeof(float));
        if (!file || samples.empty()) throw std::runtime_error("Cannot write calibration data: " + path);
    }
};
struct Projection {
    Device& device;
    CalibrationCapture* capture = nullptr;
    int k,n;
    rk_npu_mm_tuned_weights* weights=nullptr;
    int tile_override=0;
    rk_npu_w4a8_weights* w4=nullptr;
    int w4_k_tile=0;
    int w4_grouped_size=0;
    std::map<int,rk_npu_w4a8_workspace*> w4_workspaces;
    std::map<std::pair<int,int>,rk_npu_mm_tuned_workspace*> workspaces;
    rk_npu_mm_strategy strategy(int rows) {
        rk_npu_mm_autotune_config cfg;
        rk_npu_mm_autotune_config_init(&cfg,rows,n,k);
        cfg.dtype=RK_NPU_MM_F16;
        cfg.host_type=RK_NPU_MM_HOST_F32;
        cfg.allowed_npu_core_mask=7;
        cfg.allow_k_tiling=0;
        rk_npu_mm_strategy out{};
        checked(rk_npu_mm_strategy_default(&cfg,&out),"MM strategy");
        // M5 DenseBackbone's short projection policy.
        out.m_tile=std::min(rows,32);
        out.options.n_tile=tile_override?std::min(tile_override,(n+31)/32*32):
            std::min(4096,((n+2)/3+31)/32*32);
        return out;
    }
    Projection(Device& d, int in, int out, std::istream& file,
               const std::string& grouped, const std::string& base, int ordinal)
        : device(d), k(in), n(out) {
        auto b = load<uint16_t>(file, size_t(k)*n);
        if (!grouped.empty()) {
            const auto filename = "/" + std::to_string(ordinal) + ".bin";
            std::ifstream packed(grouped + filename, std::ios::binary);
            if (!packed) {
                packed.clear();
                packed.open(base + filename, std::ios::binary);
            }
            if (!packed) throw std::runtime_error("Missing W4 projection " + filename.substr(1));
            auto shape = load<uint32_t>(packed, 4);
            if (shape[0] != uint32_t(k) || shape[1] != uint32_t(n))
                throw std::runtime_error("Grouped weight shape mismatch");
            const uint32_t group_size = shape[2];
            if (group_size && (group_size > uint32_t(k) || group_size > 2048 ||
                               group_size < 32 || group_size % 32))
                throw std::runtime_error("Invalid weight group size");
            const uint32_t groups = group_size ? (k + group_size - 1) / group_size : 1;
            if (shape[3] != groups) throw std::runtime_error("Invalid weight group count");

            auto scales = load<float>(packed, size_t(groups)*n);
            auto codes = load<int8_t>(packed, size_t(k)*n);
            rk_npu_i4_weight_config config{k, n, 0};
            w4 = group_size
                ? rk_npu_w4a8_group_weights_create(device.domain, k, n, group_size,
                                                   codes.data(), scales.data())
                : rk_npu_w4a8_weights_create(device.domain, &config, codes.data(), scales.data());
            if (!w4) throw std::runtime_error("W4 resident weight creation failed");
            rk_npu_w4a8_weight_info info{};
            checked(rk_npu_w4a8_weights_query(w4, &info), "W4 weight query");
            if (info.bound_relaxed) throw std::runtime_error("Unsafe W4 K tile");
            w4_k_tile = info.config.k_tile;
            w4_grouped_size = group_size;
            return;
        }
        rk_npu_mm_autotune_config cfg;
        rk_npu_mm_autotune_config_init(&cfg,1,n,k);
        cfg.dtype=RK_NPU_MM_F16;cfg.host_type=RK_NPU_MM_HOST_F32;
        cfg.allowed_npu_core_mask=7;cfg.allow_k_tiling=0;
        checked(rk_npu_mm_tuned_weights_create(device.domain,&cfg,b.data(),b.size()*2,nullptr,&weights),"resident FP16 weights");
    }
    ~Projection() {
        for(auto entry:w4_workspaces)rk_npu_w4a8_workspace_free(entry.second);
        if(w4)rk_npu_w4a8_weights_free(w4);
        for(auto entry:workspaces)rk_npu_mm_tuned_workspace_free(entry.second);
        if(weights)rk_npu_mm_tuned_weights_free(weights);
    }
    std::vector<float> run(const std::vector<float>& a, int rows) {
        if (capture) capture->add(a, k, rows);
        if(w4) {
            auto it=w4_workspaces.find(rows);
            if(it==w4_workspaces.end()) {
                rk_npu_w4a8_config cfg;rk_npu_w4a8_config_init(&cfg,rows,n,k);
                cfg.m_tile=std::min(rows,32);cfg.k_tile=w4_k_tile;
                cfg.n_tile=std::min(8128,((n+2)/3+63)/64*64);
                cfg.npu_core_mask=7;cfg.cpu_threads=4;cfg.pipeline=RK_NPU_W4A8_CHAIN;
                auto* ws = w4_grouped_size
                    ? rk_npu_w4a8_group_workspace_create(device.domain, &cfg)
                    : rk_npu_w4a8_workspace_create(device.domain, &cfg);
                if(!ws)throw std::runtime_error("W4 workspace creation failed");
                it=w4_workspaces.emplace(rows,ws).first;
            }
            std::vector<float> output(size_t(rows)*n);
            checked(rk_npu_w4a8_run_f32(it->second,w4,a.data(),output.data(),nullptr),"W4 projection");
            return output;
        }
        auto key=std::make_pair(rows,tile_override);
        auto it=workspaces.find(key);
        if(it==workspaces.end()) {
            auto s=strategy(rows);
            rk_npu_mm_tuned_workspace* workspace=nullptr;
            checked(rk_npu_mm_tuned_workspace_create(device.domain,&s,&workspace),"MM workspace");
            it=workspaces.emplace(key,workspace).first;
        }
        std::vector<float> output(size_t(rows)*n);
        checked(rk_npu_mm_tuned_run_weights(it->second,a.data(),size_t(rows)*k*4,
                    weights,nullptr,output.data(),output.size()*4),"FP16 projection");
        return output;
    }
};
struct Layer {
    std::vector<float> input_norm,post_norm,q_norm,k_norm;
    std::unique_ptr<Projection> qkv,o,gate_up,down;
    rk_npu_attention_f16_cache* cache=nullptr;
    ~Layer() {if(cache)rk_npu_attention_f16_cache_free(cache);}
};
static std::vector<float> rmsnorm(const std::vector<float>& x,const std::vector<float>& weight,
                                  int rows,int width,float epsilon) {
    std::vector<float> output(size_t(rows)*width);
    #pragma omp parallel for if(rows>=8)
    for(int row=0;row<rows;++row) {
        const float* input=x.data()+size_t(row)*width;
        float sum=0;
        for(int i=0;i<width;++i)sum+=input[i]*input[i];
        const float scale=1.f/std::sqrt(sum/width+epsilon);
        for(int i=0;i<width;++i)output[size_t(row)*width+i]=input[i]*scale*weight[i];
    }
    return output;
}
struct Backbone {
    Device device;
    int h,f,qh,kh,d,layer_count,vocab,position=0,capacity;
    int prefill_chunk = 64;
    float epsilon,theta;
    std::vector<float> embeddings,final_norm;
    std::vector<std::unique_ptr<Layer>> layers;
    std::unique_ptr<Projection> head;
    rk_npu_attention_f16_workspace* attention=nullptr;
    std::array<double,4> timings{};
    Backbone(const std::string& path, int context,
             const std::string& grouped, const std::string& base) : capacity(context) {
        std::ifstream file(path,std::ios::binary);
        char magic[8];read_exact(file,magic,8);
        if(std::memcmp(magic,"HOJOFP16",8))throw std::runtime_error("Invalid weight format");
        uint32_t dims[7];read_exact(file,dims,sizeof(dims));
        h=dims[0];f=dims[1];qh=dims[2];kh=dims[3];d=dims[4];layer_count=dims[5];vocab=dims[6];
        read_exact(file,&epsilon,4);read_exact(file,&theta,4);
        if(h!=512||f!=2304||qh!=4||kh!=1||d!=128||layer_count!=17||vocab!=17667||
           capacity%32||capacity<32||capacity>4096||!std::isfinite(epsilon)||epsilon<=0||
           !std::isfinite(theta)||theta<=0)throw std::runtime_error("Unexpected Hojo V2 geometry");
        embeddings=load<float>(file,size_t(vocab)*h);
        rk_npu_attention_f16_config cfg;
        rk_npu_attention_f16_config_init(&cfg);
        cfg.query_heads=qh;cfg.kv_heads=kh;cfg.head_dim=d;
        cfg.max_query_rows=128;cfg.kv_tile=256;
        cfg.initial_capacity=capacity;cfg.max_capacity=capacity;
        cfg.core_mask=1;
        cfg.flags=RK_NPU_ATTENTION_F16_STABLE_SOFTMAX;
        cfg.mask_mode=RK_NPU_ATTENTION_F16_CAUSAL;
        for(int i=0;i<layer_count;++i) {
            auto layer=std::make_unique<Layer>();
            layer->input_norm=load<float>(file,h);
            layer->post_norm=load<float>(file,h);
            layer->q_norm=load<float>(file,d);
            layer->k_norm=load<float>(file,d);
            layer->qkv=std::make_unique<Projection>(device,h,(qh+2*kh)*d,file,grouped,base,4*i+0);
            layer->o=std::make_unique<Projection>(device,qh*d,h,file,grouped,base,4*i+1);
            layer->gate_up=std::make_unique<Projection>(device,h,2*f,file,grouped,base,4*i+2);
            layer->down=std::make_unique<Projection>(device,f,h,file,grouped,base,4*i+3);
            checked(rk_npu_attention_f16_cache_create(device.domain,&cfg,&layer->cache),"KV cache");
            layers.push_back(std::move(layer));
        }
        final_norm=load<float>(file,h);
        head=std::make_unique<Projection>(device,h,vocab,file,"","",0);
        // The all-FP16 vocabulary head can use one balanced N tile per core.
        // M5's 4096 cap is retained on the smaller internal projections.
        head->tile_override=((vocab+2)/3+31)/32*32;
        if(file.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Unexpected trailing weight data");
        checked(rk_npu_attention_f16_prepare(device.domain,&cfg,&attention),"attention workspace");
    }
    ~Backbone() {if(attention)rk_npu_attention_f16_workspace_free(attention);}
    void reset() {
        for(auto& layer:layers)
            checked(rk_npu_attention_f16_cache_load(device.context,layer->cache,nullptr,nullptr,0),"KV reset");
        position=0;
    }
    void qkv_prepare(const std::vector<float>& fused,Layer& layer,int rows,
                     std::vector<uint16_t>& query,std::vector<uint16_t>& key,std::vector<uint16_t>& value) {
        const int width=(qh+2*kh)*d;
        query.resize(size_t(qh)*rows*d);key.resize(size_t(kh)*rows*d);value.resize(key.size());
        for(int row=0;row<rows;++row) {
            for(int head_id=0;head_id<qh+kh;++head_id) {
                bool is_q=head_id<qh;
                int head=is_q?head_id:head_id-qh;
                const auto& norm=is_q?layer.q_norm:layer.k_norm;
                const float* source=fused.data()+size_t(row)*width+head_id*d;
                float sum=0;
                for(int j=0;j<d;++j)sum+=source[j]*source[j];
                float scale=1.f/std::sqrt(sum/d+epsilon);
                auto* output=(is_q?query.data():key.data())+(size_t(head)*rows+row)*d;
                for(int j=0;j<d/2;++j) {
                    float angle=(position+row)*std::pow(theta,-float(2*j)/d);
                    float c=std::cos(angle),s=std::sin(angle);
                    float a=source[j]*scale*norm[j],b=source[j+d/2]*scale*norm[j+d/2];
                    __fp16 lo=a*c-b*s,hi=b*c+a*s;
                    std::memcpy(output+j,&lo,2);std::memcpy(output+j+d/2,&hi,2);
                }
            }
            for(int head=0;head<kh;++head)
                for(int j=0;j<d;++j) {
                    __fp16 v=fused[size_t(row)*width+(qh+kh+head)*d+j];
                    std::memcpy(value.data()+(size_t(head)*rows+row)*d+j,&v,2);
                }
        }
    }
    std::vector<float> chunk(std::vector<float> hidden,int rows) {
        for(auto& ptr:layers) {
            Layer& layer=*ptr;
            auto start=Clock::now();
            auto normalized=rmsnorm(hidden,layer.input_norm,rows,h,epsilon);
            timings[3]+=elapsed(start);
            start=Clock::now();
            auto fused=layer.qkv->run(normalized,rows);
            timings[1]+=elapsed(start);
            start=Clock::now();
            std::vector<uint16_t> q,k,v;
            qkv_prepare(fused,layer,rows,q,k,v);
            timings[3]+=elapsed(start);
            start=Clock::now();
            checked(rk_npu_attention_f16_cache_append(device.context,layer.cache,k.data(),v.data(),rows),"KV append");
            std::vector<float> heads(size_t(rows)*qh*d);
            checked(rk_npu_attention_f16_run(device.context,attention,layer.cache,q.data(),rows,position,
                                             heads.data(),nullptr,nullptr),"causal GQA");
            timings[2]+=elapsed(start);
            start=Clock::now();
            std::vector<float> mixed(size_t(rows)*h);
            for(int row=0;row<rows;++row)
                for(int head_id=0;head_id<qh;++head_id)
                    std::copy_n(heads.data()+(size_t(head_id)*rows+row)*d,d,
                                mixed.data()+size_t(row)*h+head_id*d);
            timings[3]+=elapsed(start);
            start=Clock::now();
            auto residual=layer.o->run(mixed,rows);
            timings[1]+=elapsed(start);
            start=Clock::now();
            for(size_t i=0;i<hidden.size();++i)hidden[i]+=residual[i];
            normalized=rmsnorm(hidden,layer.post_norm,rows,h,epsilon);
            timings[3]+=elapsed(start);
            start=Clock::now();
            auto gate_up=layer.gate_up->run(normalized,rows);
            timings[1]+=elapsed(start);
            start=Clock::now();
            std::vector<float> activation(size_t(rows)*f);
            #pragma omp parallel for if(rows>=8)
            for(int row=0;row<rows;++row) {
                const float* gate=gate_up.data()+size_t(row)*2*f;
                const float* up=gate+f;
                float* out=activation.data()+size_t(row)*f;
                for (int j = 0; j < f; ++j) out[j] = gate[j] / (1.f + std::exp(-gate[j])) * up[j];
            }
            timings[3]+=elapsed(start);
            start=Clock::now();
            auto down=layer.down->run(activation,rows);
            timings[1]+=elapsed(start);
            for(size_t i=0;i<hidden.size();++i)hidden[i]+=down[i];
        }
        position+=rows;
        std::vector<float> last(hidden.end()-h,hidden.end());
        return rmsnorm(last,final_norm,1,h,epsilon);
    }
    std::pair<std::vector<float>,std::vector<float>> forward(const std::vector<float>& input) {
        if(input.empty()||input.size()%h||input.size()/h>size_t(capacity-position))
            throw std::runtime_error("Input exceeds context");
        timings.fill(0);
        auto start=Clock::now();
        std::vector<float> hidden;
        for(size_t offset=0;offset<input.size();offset+=prefill_chunk*h) {
            size_t count=std::min(size_t(prefill_chunk*h),input.size()-offset);
            hidden=chunk(std::vector<float>(input.begin()+offset,input.begin()+offset+count),count/h);
        }
        auto head_start=Clock::now();
        auto logits=head->run(hidden,1);
        timings[1]+=elapsed(head_start);
        timings[0]=elapsed(start);
        return {std::move(hidden),std::move(logits)};
    }
};
