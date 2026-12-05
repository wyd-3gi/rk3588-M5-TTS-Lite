// SPDX-License-Identifier: AGPL-3.0-only
#include "backbone.h"
#include "rknn_api.h"
#include "istft_pocketfft.h"
#include <filesystem>
#include <set>
#include <iomanip>
#include <functional>

struct Prompt {
    std::vector<uint32_t> ids;
    std::vector<int32_t> audio_codes;
    std::vector<float> speaker;
    int minimum,maximum,eos;
    explicit Prompt(const std::string& path) {
        std::ifstream file(path,std::ios::binary);
        char magic[8];read_exact(file,magic,8);
        if(std::memcmp(magic,"HOJOPROM",8))throw std::runtime_error("Invalid prompt format");
        uint32_t values[4];read_exact(file,values,sizeof(values));
        if(!values[0]||values[0]>1024||values[2]>1024||values[3]>=17667)
            throw std::runtime_error("Invalid prompt limits");
        ids=load<uint32_t>(file,values[0]);
        minimum=values[1];maximum=values[2];eos=values[3];
        audio_codes=load<int32_t>(file,17667);
        speaker=load<float>(file,2048);
    }
};
struct Speech {
    std::vector<int32_t> tokens;
    std::vector<float> hidden,coarse;
    double prefill_ms=0,decode_ms=0,sampling_ms=0,total_ms=0;
    bool eos=false;
    std::array<double,4> prefill_parts{}, decode_parts{};
};
static Speech generate(Backbone& net,const Prompt& prompt,const std::function<void(const Speech&)>& consume={}) {
    auto total=Clock::now();
    net.reset();
    std::vector<float> input;
    for(auto id:prompt.ids) {
        if(id>=uint32_t(net.vocab))throw std::runtime_error("Prompt token out of range");
        input.insert(input.end(),net.embeddings.begin()+size_t(id)*net.h,
                     net.embeddings.begin()+size_t(id+1)*net.h);
    }
    auto begin=Clock::now();
    auto state=net.forward(input);
    Speech out;
    out.prefill_ms=elapsed(begin);
    out.prefill_parts=net.timings;
    std::set<int> generated;
    for(int step=0;step<prompt.maximum;++step) {
        begin=Clock::now();
        auto scores=state.second;
        for(int token:generated) {
            float& value=scores[token];
            value=value>0?value/1.1f:value*1.1f;
        }
        int next=std::max_element(scores.begin(),scores.end())-scores.begin();
        generated.insert(next);
        out.tokens.push_back(next);
        if(prompt.audio_codes[next]>=0) {
            out.hidden.insert(out.hidden.end(),state.first.begin(),state.first.end());
            out.coarse.insert(out.coarse.end(),net.embeddings.begin()+size_t(next)*net.h,
                              net.embeddings.begin()+size_t(next+1)*net.h);
        }
        out.sampling_ms+=elapsed(begin);
        if(consume)consume(out);
        if(next==prompt.eos&&step+1>=prompt.minimum) {out.eos=true;break;}
        if(step+1==prompt.maximum)break;
        input.assign(net.embeddings.begin()+size_t(next)*net.h,
                     net.embeddings.begin()+size_t(next+1)*net.h);
        begin=Clock::now();
        state=net.forward(input);
        out.decode_ms+=elapsed(begin);
        for(size_t i=0;i<net.timings.size();++i) out.decode_parts[i]+=net.timings[i];
    }
    out.total_ms=elapsed(total);
    if(out.hidden.empty())throw std::runtime_error("No audio frames generated");
    return out;
}
static int capture_calibration(const std::string& assets, const std::string& output,
                               const char* short_prompt, const char* medium_prompt) {
    omp_set_num_threads(4);
    omp_set_dynamic(0);
    Backbone net(assets + "/lm-fp16-source.bin", 2048, "", "");
    net.prefill_chunk = 128;
    std::vector<Projection*> projections;
    for (const auto& layer : net.layers) {
        projections.insert(projections.end(), {layer->qkv.get(), layer->o.get(),
                                                layer->gate_up.get(), layer->down.get()});
    }
    std::vector<CalibrationCapture> captures(projections.size());
    for (size_t i = 0; i < projections.size(); ++i) projections[i]->capture = &captures[i];

    for (const auto* path : {short_prompt, medium_prompt}) {
        if (!generate(net, Prompt(path)).eos)
            throw std::runtime_error("Calibration prompt did not generate EOS");
    }

    std::filesystem::create_directories(output);
    for (size_t i = 0; i < captures.size(); ++i) {
        captures[i].write(output + "/" + std::to_string(i) + ".bin", projections[i]->k);
    }
    return 0;
}
struct Decoder {
    rknn_context context=0;
    uint32_t count=0;
    std::vector<rknn_tensor_attr> attrs;
    explicit Decoder(const char* path) {
        checked(rknn_init(&context,const_cast<char*>(path),0,0,nullptr),"decoder init");
        checked(rknn_set_core_mask(context,RKNN_NPU_CORE_0_1_2),"decoder mask");
        rknn_input_output_num numbers{};
        checked(rknn_query(context,RKNN_QUERY_IN_OUT_NUM,&numbers,sizeof(numbers)),"decoder counts");
        if((numbers.n_input!=3&&numbers.n_input!=4)||numbers.n_output!=2)
            throw std::runtime_error("Unexpected decoder interface");
        count=numbers.n_input;
        attrs.resize(count);
        for(uint32_t i=0;i<count;++i) {
            attrs[i].index=i;
            checked(rknn_query(context,RKNN_QUERY_INPUT_ATTR,&attrs[i],sizeof(attrs[i])),"decoder input attr");
        }
    }
    ~Decoder() { if (context) rknn_destroy(context); }
    std::pair<std::vector<float>,std::vector<float>> run(const Speech& speech,const Prompt& prompt) {
        size_t frames=speech.hidden.size()/512;
        std::vector<uint8_t> mask(frames,1);
        std::vector<rknn_input> inputs(count);
        for(uint32_t i=0;i<count;++i) {
            std::string name=attrs[i].name;
            inputs[i].index=i;
            inputs[i].fmt=RKNN_TENSOR_UNDEFINED;
            inputs[i].type=RKNN_TENSOR_FLOAT32;
            if(name=="hidden_states") {
                inputs[i].buf=const_cast<float*>(speech.hidden.data());inputs[i].size=speech.hidden.size()*4;
            }else if(name=="coarse_embeddings") {
                inputs[i].buf=const_cast<float*>(speech.coarse.data());inputs[i].size=speech.coarse.size()*4;
            }else if(name=="speaker_embedding") {
                inputs[i].buf=const_cast<float*>(prompt.speaker.data());inputs[i].size=prompt.speaker.size()*4;
            }else if(name=="valid_mask") {
                inputs[i].buf=mask.data();inputs[i].size=mask.size();inputs[i].type=RKNN_TENSOR_BOOL;
            }else throw std::runtime_error("Unknown decoder input "+name);
            size_t elements=inputs[i].size/(name=="valid_mask"?1:4);
            if(elements!=attrs[i].n_elems)
                throw std::runtime_error("Exact decoder length differs from generated audio frames");
        }
        checked(rknn_inputs_set(context,count,inputs.data()),"decoder input set");
        checked(rknn_run(context,nullptr),"decoder run");
        rknn_output output[2]{};
        for(uint32_t i=0;i<2;++i){output[i].index=i;output[i].want_float=1;}
        checked(rknn_outputs_get(context,2,output,nullptr),"decoder get");
        std::pair<std::vector<float>,std::vector<float>> result;
        for(uint32_t i=0;i<2;++i) {
            if(output[i].size!=961*frames*4) {
                rknn_outputs_release(context,2,output);
                throw std::runtime_error("Unexpected decoder spectrum length");
            }
            auto* values=static_cast<float*>(output[i].buf);
            (i==0?result.first:result.second).assign(values,values+961*frames);
        }
        checked(rknn_outputs_release(context,2,output),"decoder release");
        return result;
    }
};
using Istft = PocketIstft;
template<class T> static void save(const std::string& path,const std::vector<T>& values) {
    std::ofstream file(path,std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));
    if(!file)throw std::runtime_error("Cannot write "+path);
}
static void wav(const std::string& path,const std::vector<float>& values) {
    std::ofstream file(path,std::ios::binary);
    auto u32=[&](uint32_t x){file.write(reinterpret_cast<char*>(&x),4);};
    auto u16=[&](uint16_t x){file.write(reinterpret_cast<char*>(&x),2);};
    file.write("RIFF",4);u32(values.size()*4+36);file.write("WAVEfmt ",8);u32(16);
    u16(3);u16(1);u32(24000);u32(96000);u16(4);u16(32);
    file.write("data",4);u32(values.size()*4);
    file.write(reinterpret_cast<const char*>(values.data()),values.size()*4);
    if(!file)throw std::runtime_error("Cannot write WAV");
}

#include <unistd.h>
#include <cerrno>
struct ChunkRelease {int begin,end;double ms;};
int main(int argc,char** argv) {
 try {
    if (argc == 6 && std::string(argv[1]) == "--capture")
        return capture_calibration(argv[2], argv[3], argv[4], argv[5]);
    if (argc != 6) throw std::runtime_error("Usage: hojo_tts {fp16|w4a8} ASSETS PROMPT PREFIX REPEATS");
    const std::string mode = argv[1], assets = argv[2];
    if (mode != "fp16" && mode != "w4a8") throw std::runtime_error("Unknown Hojo precision: " + mode);
    const bool w4 = mode == "w4a8";
    omp_set_num_threads(4);
    omp_set_dynamic(0);
    Backbone net(assets + "/lm-fp16-source.bin", 2048,
                 w4 ? assets + "/g512" : "", w4 ? assets + "/g0" : "");
    Prompt prompt(argv[3]);
    Istft istft;
    const auto decoder_path = [&assets](int frames) {
        return assets + "/decoder/" + std::to_string(frames) + ".rknn";
    };
    std::map<int, std::unique_ptr<Decoder>> buckets;
    for (int n : {20, 44, 68, 92, 116})
        buckets[n] = std::make_unique<Decoder>(decoder_path(n).c_str());
    std::map<int, std::unique_ptr<Decoder>> exact_decoders;
    auto exact_decoder = [&](int frames) -> Decoder& {
        auto bucket = buckets.find(frames);
        if (bucket != buckets.end()) return *bucket->second;
        auto& decoder = exact_decoders[frames];
        if (!decoder) {
            const auto path = decoder_path(frames);
            if (!std::filesystem::is_regular_file(path))
                throw std::runtime_error("Missing exact Decoder for " + std::to_string(frames) + " frames: " + path);
            decoder = std::make_unique<Decoder>(path.c_str());
        }
        return *decoder;
    };
    // Load the standard replay Decoder outside warm inference timing.
    if (std::filesystem::is_regular_file(decoder_path(254))) exact_decoder(254);
    constexpr int fd = 3;
    int repeats=std::stoi(argv[5]);if(repeats<1||repeats>20)throw std::runtime_error("Invalid repeats");
    for(int round=-1;round<repeats;++round) {
        auto start=Clock::now();std::vector<float> streamed;
        std::vector<ChunkRelease> chunks;int emitted=0;double first_ms=-1,stream_work_ms=0;
        auto emit=[&](const float* data,size_t samples,int begin,int end) {
            if(samples!=size_t(end-begin)*480)throw std::runtime_error("Chunk size mismatch");
            streamed.insert(streamed.end(),data,data+samples);
            if(fd>=0) {
                const char* p=reinterpret_cast<const char*>(data);size_t left=samples*4;
                while(left) {
                    ssize_t bytes=::write(fd,p,left);
                    if(bytes<0&&errno==EINTR)continue;
                    if(bytes<=0)throw std::runtime_error("PCM consumer write failed");
                    p+=bytes;left-=size_t(bytes);
                }
            }
            double ready=elapsed(start);if(chunks.empty())first_ms=ready;
            chunks.push_back({begin,end,ready});emitted=end;
        };
        auto consume=[&](const Speech& current) {
            const int begin=emitted,end=begin+(begin?24:8),need=end+12;
            const int available=current.hidden.size()/512;
            if(available<need)return;
            auto work=Clock::now();const int lo=std::max(0,begin-80),length=need-lo;
            auto it=buckets.find(length);if(it==buckets.end())throw std::runtime_error("Missing stream bucket");
            Speech window;
            window.hidden.assign(current.hidden.begin()+size_t(lo)*512,current.hidden.begin()+size_t(need)*512);
            window.coarse.assign(current.coarse.begin()+size_t(lo)*512,current.coarse.begin()+size_t(need)*512);
            auto spectra=it->second->run(window,prompt);
            auto pcm = istft.crop(spectra.first, spectra.second, begin-lo, end-lo);
            emit(pcm.data(), pcm.size(), begin, end);
            stream_work_ms += elapsed(work);
        };
        auto speech=generate(net,prompt,consume);const int frames=speech.hidden.size()/512;
        const bool tail_window=frames>=116 && frames-emitted<=32;
        auto begin=Clock::now();std::pair<std::vector<float>,std::vector<float>>spectra;
        int tail_lo=0;
        if(tail_window){tail_lo=frames-116;Speech window;window.hidden.assign(speech.hidden.begin()+size_t(tail_lo)*512,speech.hidden.end());window.coarse.assign(speech.coarse.begin()+size_t(tail_lo)*512,speech.coarse.end());spectra=buckets.at(116)->run(window,prompt);}else spectra=exact_decoder(frames).run(speech,prompt);
        double final_decoder_ms=elapsed(begin);
        begin=Clock::now();auto tail_pcm=(tail_window && emitted<frames)
            ? istft.crop(spectra.first,spectra.second,emitted-tail_lo,frames-tail_lo)
            : istft.run(spectra.first,spectra.second);double final_istft_ms=elapsed(begin);
        const bool cropped_tail=tail_window && emitted<frames;
        if(emitted>frames||tail_pcm.size()!=size_t(frames-(cropped_tail?emitted:tail_lo))*480)throw std::runtime_error("Invalid stream tail");
        if(emitted<frames)emit(tail_pcm.data()+(cropped_tail?0:size_t(emitted-tail_lo)*480),size_t(frames-emitted)*480,emitted,frames);
        const double total_ms=elapsed(start);
        // This optional full reconstruction verifies the emitted stream after
        // all PCM has been written; its time is reported separately.
        double verification_ms=0;std::vector<float>reference;
        if (tail_window && std::filesystem::is_regular_file(decoder_path(frames))) {
            begin = Clock::now();
            auto all = exact_decoder(frames).run(speech, prompt);
            reference = istft.run(all.first, all.second);
            verification_ms = elapsed(begin);
        } else if (!tail_window) {
            reference = std::move(tail_pcm);
        }
        if (!reference.empty() && streamed.size() != reference.size())
            throw std::runtime_error("PCM length differs");
        double worst_gap=0;
        for(size_t i=1;i<chunks.size();++i)
            worst_gap=std::max(worst_gap,chunks[i].ms-(first_ms+chunks[i].begin*20.));
        if(round>=0) {
            std::string prefix=std::string(argv[4])+"-"+std::to_string(round);
            save(prefix+"-tokens.i32",speech.tokens);save(prefix+"-hidden.f32",speech.hidden);save(prefix+"-coarse.f32",speech.coarse);
            save(prefix+"-pcm.f32",streamed);if (!reference.empty()) save(prefix+"-full-pcm.f32",reference);wav(prefix+".wav",streamed);
            std::cout<<std::setprecision(9)<<"{\"round\":"<<round<<",\"frames\":"<<frames<<",\"eos\":"<<(speech.eos?"true":"false")
                <<",\"first_pcm_ms\":"<<first_ms<<",\"first_chunk_frames\":"<<chunks.front().end
                <<",\"prefill_ms\":"<<speech.prefill_ms<<",\"decode_ms\":"<<speech.decode_ms
                <<",\"prefill_projection_ms\":"<<speech.prefill_parts[1]
                <<",\"prefill_attention_ms\":"<<speech.prefill_parts[2]
                <<",\"decode_projection_ms\":"<<speech.decode_parts[1]
                <<",\"decode_attention_ms\":"<<speech.decode_parts[2]
                <<",\"decode_host_ms\":"<<speech.decode_parts[3]
                <<",\"stream_work_ms\":"<<stream_work_ms<<",\"final_decoder_ms\":"<<final_decoder_ms
                <<",\"final_istft_ms\":"<<final_istft_ms<<",\"total_ms\":"<<total_ms
                <<",\"tail_window\":"<<(tail_window?"true":"false")<<",\"verification_ms_excluded\":"<<verification_ms
                <<",\"audio_seconds\":"<<frames*.02<<",\"rtf\":"<<total_ms/(frames*20.)
                <<",\"pcm_fd\":"<<fd<<",\"worst_gap_ms\":"<<worst_gap<<",\"chunks\":[";
            for(size_t i=0;i<chunks.size();++i) {
                if(i)std::cout<<",";
                std::cout<<"{\"begin\":"<<chunks[i].begin<<",\"end\":"<<chunks[i].end<<",\"ms\":"<<chunks[i].ms<<"}";
            }
            std::cout<<"]}"<<std::endl;
        }
    }
 }catch(const std::exception& error){std::cerr<<error.what()<<"\n";return 1;}
}
