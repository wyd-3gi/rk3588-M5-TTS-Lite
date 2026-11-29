//! Embedding-driven Llama decoder with native KV storage and no vocabulary head.
use super::{Batch, Geometry, Layer, LayerPass, Linear, Projection, Timings, dimension};
use crate::model::{
    ModelOptions,
    checkpoint::{QuantLoader, TensorStore},
    cpu::Cpu,
    trace::Trace,
};
use crate::npu::{Attention, Backend, FloatBackend};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::sync::Arc;

pub struct DenseBackbone {
    options: ModelOptions,
    geometry: Geometry,
    layers: Vec<Layer>,
    caches: Vec<Attention>,
    cpu: Cpu,
    trace: Trace,
    cosine: Vec<f32>,
    sine: Vec<f32>,
    final_norm: Vec<f32>,
    final_epsilon: f32,
    batch: Batch,
    position: usize,
    timings: Timings,
}

impl DenseBackbone {
    pub fn load(options: ModelOptions) -> Result<Self> {
        Self::load_in_domain(options, 15)
    }

    /// Select the IOMMU domain used by the entire embedding decoder.
    pub fn load_in_domain(options: ModelOptions, iommu_domain: u32) -> Result<Self> {
        let config: Value =
            serde_json::from_slice(&std::fs::read(options.path.join("config.json"))?)?;
        ensure!(
            config["model_type"] == "llama"
                && config["hidden_act"] == "silu"
                && !config["attention_bias"].as_bool().unwrap_or(false)
                && !config["mlp_bias"].as_bool().unwrap_or(false)
                && !config["use_sliding_window"].as_bool().unwrap_or(false),
            "embedding backbone requires Llama with SiLU, causal attention and bias-free projections"
        );
        let h = dimension(&config, "hidden_size")?;
        let f = dimension(&config, "intermediate_size")?;
        let qh = dimension(&config, "num_attention_heads")?;
        let kh = dimension(&config, "num_key_value_heads")?;
        let d = dimension(&config, "head_dim")?;
        let count = dimension(&config, "num_hidden_layers")?;
        ensure!(
            d.is_multiple_of(32)
                && kh <= 32
                && qh.is_multiple_of(kh)
                && options.context.is_multiple_of(32)
                && options.context > 0
                && options.context <= 32768
                && options.context <= dimension(&config, "max_position_embeddings")?
                && (1..=options.context).contains(&options.chunk)
                && options.threads > 0
                && options.prefill_ubatches == 1
                && !options.compress_w8a8,
            "unsupported embedding backbone geometry or backend options"
        );
        let scalar = |field: &str| -> Result<f32> {
            let v = config[field]
                .as_f64()
                .with_context(|| format!("missing {field}"))? as f32;
            ensure!(v.is_finite() && v > 0., "invalid {field}");
            Ok(v)
        };
        let epsilon = scalar("rms_norm_eps")?;
        let final_epsilon = scalar("final_rms_norm_eps")?;
        // Use the source model's resolved frequencies, including any RoPE scaling.
        let frequencies: Vec<f32> = serde_json::from_value(config["rope_inv_freq"].clone())?;
        ensure!(
            frequencies.len() == d / 2 && frequencies.iter().all(|x| x.is_finite() && *x > 0.),
            "invalid rotary frequencies"
        );
        let scale = scalar("rope_attention_scale")?;
        let mut cosine = Vec::with_capacity(options.context * d / 2);
        let mut sine = Vec::with_capacity(cosine.capacity());
        for position in 0..options.context {
            for frequency in &frequencies {
                let (s, c) = (position as f32 * frequency).sin_cos();
                cosine.push(c * scale);
                sine.push(s * scale);
            }
        }

        let cpu = Cpu::new(options.threads)?;
        let backend = Backend::new(&options, iommu_domain)?;
        let float = FloatBackend::for_decoder(backend.clone());
        let quant = if config["quantization_config"].is_null() {
            None
        } else {
            Some(Arc::new(QuantLoader::open(&options.path, &config)?))
        };
        let fp_store = if quant.is_none() {
            Some(TensorStore::open(&options.path)?)
        } else {
            None
        };
        let store = if let Some(quant) = &quant {
            &quant.store
        } else {
            fp_store.as_ref().unwrap()
        };
        let norm = |name: &str| {
            let tensor = store.get(name)?;
            tensor.require_shape(&[h], name)?;
            tensor.floats()
        };
        let project = |modules: Vec<(String, usize)>, k| {
            if let Some(loader) = &quant {
                let count = modules
                    .iter()
                    .filter(|(name, _)| loader.quantized(name))
                    .count();
                if count != 0 {
                    ensure!(
                        count == modules.len(),
                        "a fused projection must use one precision"
                    );
                    return Projection::load(&backend, loader, &cpu, modules, k);
                }
            }
            Projection::floating_fused(&float, store, modules, k)
        };
        let linear = |name: &str, n, k| {
            if let Some(loader) = &quant
                && loader.quantized(name)
            {
                Linear::load(&backend, loader, &cpu, name, n, k)
            } else {
                Linear::floating(&float, store, name, n, k)
            }
        };
        let mut layers = Vec::with_capacity(count);
        let mut caches = Vec::with_capacity(count);
        let mut scratch = 0;
        for index in 0..count {
            let prefix = format!("model.layers.{index}");
            let name = |suffix| format!("{prefix}.{suffix}");
            let qkv = project(
                vec![
                    (name("self_attn.q_proj"), qh * d),
                    (name("self_attn.k_proj"), kh * d),
                    (name("self_attn.v_proj"), kh * d),
                ],
                h,
            )?;
            let gate_up = project(
                vec![(name("mlp.gate_proj"), f), (name("mlp.up_proj"), f)],
                h,
            )?;
            scratch = scratch
                .max(qkv.scratch_width())
                .max(gate_up.scratch_width());
            layers.push(Layer {
                input_norm: norm(&name("input_layernorm.weight"))?,
                post_norm: norm(&name("post_attention_layernorm.weight"))?,
                q_norm: Vec::new(),
                k_norm: Vec::new(),
                qkv,
                gate_up,
                o: linear(&name("self_attn.o_proj"), h, qh * d)?,
                down: linear(&name("mlp.down_proj"), h, f)?,
            });
            caches.push(backend.attention(qh, kh, d, 1. / (d as f32).sqrt())?);
        }
        let final_norm = norm("model.norm.weight")?;
        store.release_pages()?;
        let geometry = Geometry {
            h,
            f,
            qh,
            kh,
            d,
            epsilon,
            embedding_multiplier: 1.,
            residual_multiplier: 1.,
        };
        Ok(Self {
            batch: Batch::new(options.chunk, geometry, scratch),
            options,
            geometry,
            layers,
            caches,
            cpu,
            cosine,
            sine,
            final_norm,
            final_epsilon,
            trace: Trace::from_environment()?,
            position: 0,
            timings: Timings::default(),
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.geometry.h
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) -> Result<()> {
        for cache in &self.caches {
            cache.reset()?;
        }
        self.position = 0;
        self.timings = Timings::default();
        Ok(())
    }

    /// Consume consecutive embeddings, returning only the newest normalized hidden row.
    pub fn forward_embeddings(&mut self, input: &[f32]) -> Result<&[f32]> {
        let h = self.hidden_size();
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(h),
            "invalid embedding shape"
        );
        let rows = input.len() / h;
        ensure!(
            rows <= self.options.context - self.position,
            "embedding backbone context exceeded"
        );
        let pass = LayerPass {
            cpu: &self.cpu,
            trace: &self.trace,
            cosine: &self.cosine,
            sine: &self.sine,
            geometry: self.geometry,
        };
        for chunk in input.chunks(self.options.chunk * h) {
            let batch = &mut self.batch;
            batch.hidden[..chunk.len()].copy_from_slice(chunk);
            batch.position = self.position;
            batch.rows = chunk.len() / h;
            for (i, (layer, cache)) in self.layers.iter().zip(&self.caches).enumerate() {
                pass.single(layer, cache, i as i32, batch, &mut self.timings)?;
            }
            self.position += batch.rows;
        }
        let batch = &mut self.batch;
        self.cpu.norm(
            &batch.hidden[(batch.rows - 1) * h..batch.rows * h],
            &mut batch.normalized[..h],
            &self.final_norm,
            self.final_epsilon,
        );
        Ok(&batch.normalized[..h])
    }
}
