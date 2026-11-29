#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>

#include "rknn_api.h"

enum {
    WIDTH = 512, BOOKS = 16, VOCAB = 2051, BLOCK = 4, HOP = 1920,
    WINDOW = 71, HEAD = 64, TAIL = 2400, SAMPLE_RATE = 24000,
    CONTEXT = 2048, MAX_FRAMES = 250, STATE_COUNT = 22, MAX_IO = 32
};

typedef struct { void *data; size_t size; } Blob;
typedef struct {
    rknn_context ctx;
    rknn_input_output_num count;
    rknn_tensor_attr in[MAX_IO], out[MAX_IO];
    rknn_input input[MAX_IO];
    rknn_output output[MAX_IO];
} Graph;
typedef struct { FILE *to, *from; pid_t pid; } Process;
typedef struct { int in, out; float *current, *next, *initial; size_t bytes; } State;
typedef struct {
    Graph graph;
    State state[STATE_COUNT];
    const float *cosine, *sine;
    int codes, cos_in, sin_in, mask_in, audio, offset;
    int32_t code_input[BOOKS * BLOCK];
    float mask[BLOCK * (WINDOW + BLOCK)], pcm[BLOCK * HOP];
} Codec;

static void fail(const char *message)
{
    fprintf(stderr, "m5-tts: %s\n", message);
    exit(EXIT_FAILURE);
}

static void check_rknn(int rc, const char *operation)
{
    if (rc) {
        fprintf(stderr, "m5-tts: %s returned %d\n", operation, rc);
        exit(EXIT_FAILURE);
    }
}

static void *allocate(size_t count, size_t size)
{
    void *memory = calloc(count, size);
    if (!memory) fail("out of memory");
    return memory;
}

static char *path(const char *directory, const char *name)
{
    const size_t size = strlen(directory) + strlen(name) + 2;
    char *joined = allocate(size, 1);
    snprintf(joined, size, "%s/%s", directory, name);
    return joined;
}

static Blob map_file(const char *directory, const char *name)
{
    char *filename = directory ? path(directory, name) : strdup(name);
    if (!filename) fail("out of memory");
    int fd = open(filename, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) < 0 || st.st_size <= 0) {
        fprintf(stderr, "m5-tts: cannot read %s\n", filename);
        exit(EXIT_FAILURE);
    }
    Blob blob = {mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0), (size_t)st.st_size};
    close(fd);
    free(filename);
    if (blob.data == MAP_FAILED) fail("cannot map runtime asset");
    return blob;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void write_all(FILE *stream, const void *data, size_t bytes)
{
    if (fwrite(data, 1, bytes, stream) != bytes) fail("cannot write to file or process");
}

static void read_all(FILE *stream, void *data, size_t bytes)
{
    if (fread(data, 1, bytes, stream) != bytes) fail("Backbone terminated or returned truncated data");
}

static Process launch(char *const argv[], int connect_stdin)
{
    int request[2], response[2];
    if (pipe(request) || pipe(response)) fail("cannot create process pipes");
    pid_t child = fork();
    if (child < 0) fail("cannot start Backbone");
    if (child == 0) {
        if ((connect_stdin && dup2(request[0], STDIN_FILENO) < 0) ||
            dup2(response[1], STDOUT_FILENO) < 0) _exit(126);
        close(request[0]); close(request[1]); close(response[0]); close(response[1]);
        execvp(argv[0], argv);
        perror(argv[0]);
        _exit(127);
    }
    close(request[0]);
    close(response[1]);
    FILE *to = NULL;
    if (connect_stdin) {
        to = fdopen(request[1], "wb");
        if (!to) fail("cannot open Backbone input");
    } else {
        close(request[1]);
    }
    FILE *from = fdopen(response[0], "rb");
    if (!from) fail("cannot open Backbone output");
    return (Process){to, from, child};
}

static void finish(Process process)
{
    if (process.to) fclose(process.to);
    fclose(process.from);
    int status;
    pid_t waited;
    do { waited = waitpid(process.pid, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != process.pid || !WIFEXITED(status) || WEXITSTATUS(status))
        fail("Backbone process exited with an error");
}

static size_t tokenize(const char *runner, const char *assets, const char *transcript,
                       const char *text, uint32_t ids[CONTEXT])
{
    const char prefix[] = "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
                          "<|speaker_start|>None<|speaker_end|><|lang_begin|>Chinese<|lang_end|>";
    const size_t bytes = sizeof(prefix) + strlen(transcript) + strlen(text);
    char *prompt = allocate(bytes, 1);
    snprintf(prompt, bytes, "%s%s%s", prefix, transcript, text);
    char *tokenizer = path(assets, "tokenizer.json");
    char *command[] = {(char *)runner, "--tokenize", tokenizer, prompt, NULL};
    Process process = launch(command, 0);
    uint32_t count;
    read_all(process.from, &count, sizeof(count));
    if (!count || count > CONTEXT) fail("tokenized prompt exceeds context");
    read_all(process.from, ids, count * sizeof(*ids));
    finish(process);
    free(tokenizer);
    free(prompt);
    return count;
}

static Process open_backbone(const char *runner, const char *assets)
{
    char *model = path(assets, "backbone");
    char *argv[] = {(char *)runner, model, "--context", "2048", "--threads", "4",
                    "--cpu-mask", "240", "--npu-mask", "7", "--iommu-domain", "0", NULL};
    Process process = launch(argv, 1);
    free(model);
    uint32_t width;
    read_all(process.from, &width, sizeof(width));
    if (width != WIDTH) fail("unexpected Backbone hidden size");
    return process;
}

static void backbone_run(Process process, const float *values, int rows, float *output)
{
    int32_t header = rows;
    write_all(process.to, &header, sizeof(header));
    write_all(process.to, values, (size_t)abs(rows) * WIDTH * sizeof(float));
    if (fflush(process.to)) fail("cannot flush Backbone input");
    read_all(process.from, output, WIDTH * sizeof(float));
}

static void graph_open(Graph *graph, const char *assets, const char *name)
{
    char *model = path(assets, name);
    check_rknn(rknn_init(&graph->ctx, model, 0, 0, NULL), name);
    free(model);
    check_rknn(rknn_set_core_mask(graph->ctx, RKNN_NPU_CORE_0_1_2), "rknn_set_core_mask");
    check_rknn(rknn_query(graph->ctx, RKNN_QUERY_IN_OUT_NUM, &graph->count,
                         sizeof(graph->count)), "rknn_query inputs/outputs");
    if (graph->count.n_input > MAX_IO || graph->count.n_output > MAX_IO)
        fail("unexpected model I/O count");
    for (uint32_t i = 0; i < graph->count.n_input; i++) {
        rknn_tensor_attr *attr = &graph->in[i];
        attr->index = i;
        check_rknn(rknn_query(graph->ctx, RKNN_QUERY_INPUT_ATTR, attr, sizeof(*attr)),
                   "rknn_query input attributes");
        graph->input[i] = (rknn_input){
            .index = i, .size = attr->n_elems * 4u,
            .fmt = attr->fmt == RKNN_TENSOR_UNDEFINED ? RKNN_TENSOR_NCHW : attr->fmt,
            .type = strcmp(attr->name, "codes") == 0 ? RKNN_TENSOR_INT32 : RKNN_TENSOR_FLOAT32
        };
    }
    for (uint32_t i = 0; i < graph->count.n_output; i++) {
        rknn_tensor_attr *attr = &graph->out[i];
        attr->index = i;
        check_rknn(rknn_query(graph->ctx, RKNN_QUERY_OUTPUT_ATTR, attr, sizeof(*attr)),
                   "rknn_query output attributes");
        graph->output[i] = (rknn_output){
            .index = i, .is_prealloc = 1, .want_float = 1, .size = attr->n_elems * sizeof(float)
        };
    }
}

static int tensor(const Graph *graph, int output, const char *name, size_t count)
{
    const rknn_tensor_attr *attrs = output ? graph->out : graph->in;
    uint32_t total = output ? graph->count.n_output : graph->count.n_input;
    for (uint32_t i = 0; i < total; i++) {
        if (strcmp(name, attrs[i].name) == 0 && (!count || count == attrs[i].n_elems)) return (int)i;
    }
    fprintf(stderr, "m5-tts: missing tensor or incorrect size for %s\n", name);
    exit(EXIT_FAILURE);
}

static void graph_run(Graph *graph)
{
    check_rknn(rknn_inputs_set(graph->ctx, graph->count.n_input, graph->input), "rknn_inputs_set");
    check_rknn(rknn_run(graph->ctx, NULL), "rknn_run");
    check_rknn(rknn_outputs_get(graph->ctx, graph->count.n_output, graph->output, NULL),
               "rknn_outputs_get");
    check_rknn(rknn_outputs_release(graph->ctx, graph->count.n_output, graph->output),
               "rknn_outputs_release");
}

static void codec_open(Codec *codec, const char *assets, const float *rope)
{
    Graph *graph = &codec->graph;
    graph_open(graph, assets, "codec_phase.rknn");
    if (graph->count.n_input != STATE_COUNT + 4 || graph->count.n_output != STATE_COUNT + 1)
        fail("unexpected Codec graph I/O");
    codec->codes = tensor(graph, 0, "codes", BOOKS * BLOCK);
    codec->cos_in = tensor(graph, 0, "rope_cos", BLOCK * HEAD);
    codec->sin_in = tensor(graph, 0, "rope_sin", BLOCK * HEAD);
    codec->mask_in = tensor(graph, 0, "attention_mask", BLOCK * (WINDOW + BLOCK));
    codec->audio = tensor(graph, 1, "audio", BLOCK * HOP);
    graph->input[codec->codes].buf = codec->code_input;
    graph->input[codec->mask_in].buf = codec->mask;
    graph->output[codec->audio].buf = codec->pcm;
    codec->cosine = rope;
    codec->sine = rope + (MAX_FRAMES + 16) * HEAD;
    for (int i = 0; i < STATE_COUNT; ++i) {
        char input[24] = "past", output[24] = "present";
        if (i) {
            snprintf(input, sizeof(input), "conv_%d", i - 1);
            snprintf(output, sizeof(output), "next_conv_%d", i - 1);
        }
        State *state = &codec->state[i];
        state->in = tensor(graph, 0, input, 0);
        size_t n = graph->in[state->in].n_elems;
        state->out = tensor(graph, 1, output, n);
        state->bytes = n * sizeof(float);
        state->current = allocate(n, sizeof(float));
        state->next = allocate(n, sizeof(float));
        state->initial = allocate(n, sizeof(float));
    }
}

static void codec_run(Codec *codec, const int32_t *codes, int frames)
{
    Graph *graph = &codec->graph;
    for (int c = 0; c < BOOKS; ++c)
        for (int i = 0; i < BLOCK; ++i)
            codec->code_input[c * BLOCK + i] = i < frames ? codes[i * BOOKS + c] : 0;
    const int offset = codec->offset;
    graph->input[codec->cos_in].buf = (void *)(codec->cosine + offset * HEAD);
    graph->input[codec->sin_in].buf = (void *)(codec->sine + offset * HEAD);
    for (int i = 0; i < BLOCK; ++i) {
        for (int j = 0; j < WINDOW + BLOCK; ++j) {
            const int key = offset - WINDOW + j;
            const int distance = offset + i - key;
            codec->mask[i * (WINDOW + BLOCK) + j] =
                (key >= 0 && distance >= 0 && distance <= WINDOW) ? 0.f : -10000.f;
        }
    }
    for (int i = 0; i < STATE_COUNT; ++i) {
        State *state = &codec->state[i];
        graph->input[state->in].buf = state->current;
        graph->output[state->out].buf = state->next;
    }
    graph_run(graph);
    for (int i = 0; i < STATE_COUNT; ++i) {
        State *state = &codec->state[i];
        float *swap = state->current;
        state->current = state->next;
        state->next = swap;
    }
    codec->offset += frames;
}

static void write_wav(const char *filename, const float *pcm, uint32_t samples)
{
    FILE *file = fopen(filename, "wb");
    if (!file) fail("cannot create WAV");
    uint32_t bytes = samples * 2, riff_size = 36 + bytes;
    uint32_t format_size = 16, rate = SAMPLE_RATE, byte_rate = SAMPLE_RATE * 2;
    uint16_t mono_pcm[] = {1, 1}, sample_format[] = {2, 16};
    write_all(file, "RIFF", 4);
    write_all(file, &riff_size, sizeof(riff_size));
    write_all(file, "WAVEfmt ", 8);
    write_all(file, &format_size, sizeof(format_size));
    write_all(file, mono_pcm, sizeof(mono_pcm));
    write_all(file, &rate, sizeof(rate));
    write_all(file, &byte_rate, sizeof(byte_rate));
    write_all(file, sample_format, sizeof(sample_format));
    write_all(file, "data", 4);
    write_all(file, &bytes, sizeof(bytes));
    for (uint32_t i = 0; i < samples; ++i) {
        if (!isfinite(pcm[i])) fail("Codec returned non-finite audio");
        const float bounded = fminf(1.f, fmaxf(-1.f, pcm[i]));
        const int16_t value = (int16_t)lrintf(bounded * 32767.f);
        write_all(file, &value, sizeof(value));
    }
    if (fclose(file)) fail("cannot finish WAV");
}

int main(int argc, char **argv)
{
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "Usage: %s ASSETS EMBEDDING_BACKBONE VOICE_BIN OUTPUT_WAV TEXT [REPEATS]\n", argv[0]);
        return EXIT_FAILURE;
    }
    char *repeat_end = NULL;
    long repeats = argc == 7 ? strtol(argv[6], &repeat_end, 10) : 1;
    if (repeats < 1 || repeats > 100 || (repeat_end && *repeat_end) || !*argv[5] || strstr(argv[5], "<|"))
        fail("provide normalized Mandarin text and a repeat count between 1 and 100");
    signal(SIGPIPE, SIG_IGN);
    setenv("RKNN_V2_PACKED_TRANSPOSE_PAD", "1", 0);
    setenv("RKNN_V2_CPU_GATHER_CONST_NOSYNC", "1", 0);
    const char *assets = argv[1];
    const Blob voice = map_file(NULL, argv[3]);
    const uint32_t *header = voice.data;
    if (voice.size < 16 || memcmp(header, "M5V1", 4)) fail("invalid voice header");
    const size_t voice_frames = header[1], text_bytes = header[2], minimum_frames = header[3];
    if (voice_frames < 8 || voice_frames > CONTEXT || !text_bytes || text_bytes > 65536 ||
        minimum_frames >= MAX_FRAMES || voice.size != 16 + voice_frames * (BOOKS + WIDTH) * 4 + text_bytes)
        fail("invalid voice asset dimensions");
    const int32_t *voice_codes = (const int32_t *)(header + 4);
    const float *voice_embedding = (const float *)(voice_codes + voice_frames * BOOKS);
    const char *transcript = (const char *)(voice_embedding + voice_frames * WIDTH);
    if (transcript[text_bytes - 1] || strnlen(transcript, text_bytes) != text_bytes - 1 ||
        strstr(transcript, "<|")) fail("invalid voice transcript");
    const Blob text_table = map_file(assets, "text_embeddings.f32");
    const Blob noise = map_file(assets, "log_noise.f32");
    const Blob rope = map_file(assets, "codec_rope.f32");
    if (text_table.size % (WIDTH * sizeof(float)) ||
        noise.size != MAX_FRAMES * BOOKS * VOCAB * sizeof(float) ||
        rope.size != 2 * (MAX_FRAMES + 16) * HEAD * sizeof(float)) fail("invalid runtime asset dimensions");

    uint32_t ids[CONTEXT];
    size_t tokens = tokenize(argv[2], assets, transcript, argv[5], ids);
    const size_t prompt_rows = tokens + voice_frames;
    if (prompt_rows + MAX_FRAMES > CONTEXT) fail("prompt exceeds Backbone context");
    float *prompt = allocate(prompt_rows * WIDTH, sizeof(float));
    for (size_t i = 0; i < tokens; ++i) {
        if (ids[i] >= text_table.size / (WIDTH * sizeof(float))) fail("token ID exceeds embedding table");
        memcpy(prompt + i * WIDTH, (const float *)text_table.data + (size_t)ids[i] * WIDTH,
               WIDTH * sizeof(float));
    }
    memcpy(prompt + tokens * WIDTH, voice_embedding, voice_frames * WIDTH * sizeof(float));

    Process backbone = open_backbone(argv[2], assets);
    Graph depth = {0};
    graph_open(&depth, assets, "depth_frame.rknn");
    if (depth.count.n_input != 3 || depth.count.n_output != 2) fail("unexpected Depth graph I/O");
    int hidden_in = tensor(&depth, 0, "hidden", WIDTH);
    int noise_in = tensor(&depth, 0, "log_noise", BOOKS * VOCAB);
    int eos_in = tensor(&depth, 0, "block_eos", 1);
    int codes_out = tensor(&depth, 1, "codes_float", BOOKS);
    int next_out = tensor(&depth, 1, "next_hidden", WIDTH);
    float hidden[WIDTH], next_hidden[WIDTH], sampled[BOOKS], block_eos;
    depth.input[hidden_in].buf = hidden;
    depth.input[eos_in].buf = &block_eos;
    depth.output[codes_out].buf = sampled;
    depth.output[next_out].buf = next_hidden;

    Codec codec = {0};
    codec_open(&codec, assets, rope.data);
    for (int offset = 0; offset < 8; offset += BLOCK)
        codec_run(&codec, voice_codes + (voice_frames - 8 + offset) * BOOKS, BLOCK);
    for (int i = 0; i < STATE_COUNT; ++i)
        memcpy(codec.state[i].initial, codec.state[i].current, codec.state[i].bytes);

    float *audio = allocate(MAX_FRAMES * HOP, sizeof(float));
    size_t samples = 0;
    for (long rep = 0; rep < repeats; ++rep) {
        codec.offset = 8;
        for (int i = 0; i < STATE_COUNT; ++i)
            memcpy(codec.state[i].current, codec.state[i].initial, codec.state[i].bytes);
        int32_t block[BOOKS * BLOCK];
        int pending = 0, eos = 0;
        samples = 0;
        double begin = now(), t_backbone = 0, t_depth = 0, t_codec = 0, ttfa = 0;
        for (int i = 0; i < MAX_FRAMES; ++i) {
            double start = now();
            backbone_run(backbone, i ? next_hidden : prompt, i ? 1 : -(int)prompt_rows, hidden);
            t_backbone += now() - start;
            block_eos = i <= (int)minimum_frames;
            depth.input[noise_in].buf = (float *)noise.data + (size_t)i * BOOKS * VOCAB;
            start = now();
            graph_run(&depth);
            t_depth += now() - start;
            eos = 1;
            for (int k = 0; k < BOOKS; ++k) {
                float id = sampled[k];
                if (!isfinite(id) || id < 0 || id >= VOCAB || id != truncf(id))
                    fail("Depth returned an invalid code");
                if (id != 0) eos = 0;
                int32_t code = (int32_t)id - 1;
                block[pending * BOOKS + k] = code < 0 ? 0 : code > 2047 ? 2047 : code;
            }
            if (eos) break;
            if (++pending == BLOCK) {
                start = now();
                codec_run(&codec, block, pending);
                t_codec += now() - start;
                memcpy(audio + samples, codec.pcm, BLOCK * HOP * sizeof(float));
                samples += BLOCK * HOP;
                if (ttfa == 0 && samples > TAIL) ttfa = now() - begin;
                pending = 0;
            }
        }
        if (pending) {
            double start = now();
            codec_run(&codec, block, pending);
            t_codec += now() - start;
            memcpy(audio + samples, codec.pcm, (size_t)pending * HOP * sizeof(float));
            samples += (size_t)pending * HOP;
        }
        if (samples <= TAIL) fail("no complete PCM generated");
        samples -= TAIL;
        const double elapsed = now() - begin;
        const double seconds = (double)samples / SAMPLE_RATE;
        printf("run=%ld audio_s=%.3f elapsed_s=%.3f rtf=%.3f first_pcm_s=%.3f backbone_s=%.3f depth_s=%.3f codec_s=%.3f eos=%d\n",
               rep + 1, seconds, elapsed, elapsed / seconds, ttfa ? ttfa : elapsed, t_backbone, t_depth, t_codec, eos);
    }
    write_wav(argv[4], audio, (uint32_t)samples);
    finish(backbone);
    rknn_destroy(depth.ctx);
    rknn_destroy(codec.graph.ctx);
    for (int i = 0; i < STATE_COUNT; ++i) {
        free(codec.state[i].current);
        free(codec.state[i].next);
        free(codec.state[i].initial);
    }
    free(audio);
    free(prompt);
    munmap(voice.data, voice.size);
    munmap(text_table.data, text_table.size);
    munmap(noise.data, noise.size);
    munmap(rope.data, rope.size);
    return EXIT_SUCCESS;
}
