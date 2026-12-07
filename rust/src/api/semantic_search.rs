use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use rayon::prelude::*;
use std::path::Path;
use tokenizers::{PaddingParams, Tokenizer};

struct SemanticEngine {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

static ENGINE: OnceCell<Mutex<SemanticEngine>> = OnceCell::new();

#[derive(Debug, Clone)]
pub struct SongVector {
    pub path: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SemanticMatch {
    pub path: String,
    pub score: f32,
}

/// Initializes the all-MiniLM-L6-v2 engine from local model files:
/// `config.json`, `tokenizer.json`, and `model.safetensors`.
pub fn init_semantic_engine(model_dir: String) -> Result<bool> {
    if ENGINE.get().is_some() {
        return Ok(true);
    }

    let dir = Path::new(&model_dir);
    let config_path = dir.join("config.json");
    let tokenizer_path = dir.join("tokenizer.json");
    let weights_path = dir.join("model.safetensors");

    let config_str = std::fs::read_to_string(&config_path)
        .map_err(|e| anyhow!("Failed to read config.json: {e}"))?;
    let config: Config = serde_json::from_str(&config_str)?;

    let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow!("Failed to load tokenizer.json: {e}"))?;
    tokenizer.with_padding(Some(PaddingParams::default()));

    let device = Device::Cpu;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_path], DTYPE, &device)?
    };
    let model = BertModel::load(vb, &config)?;

    let _ = ENGINE.set(Mutex::new(SemanticEngine {
        model,
        tokenizer,
        device,
    }));

    Ok(true)
}

/// Generates a normalized 384-dimensional embedding vector for a song or search query.
pub fn embed_text(text: String) -> Result<Vec<f32>> {
    let engine_lock = ENGINE
        .get()
        .ok_or_else(|| anyhow!("Semantic engine not initialized"))?;
    let engine = engine_lock.lock();

    let encoding = engine
        .tokenizer
        .encode(text, true)
        .map_err(|e| anyhow!("Tokenization failed: {e}"))?;

    let ids: Vec<u32> = encoding.get_ids().to_vec();
    let mask: Vec<u32> = encoding.get_attention_mask().to_vec();
    let token_type_ids = vec![0u32; ids.len()];

    let input_ids = Tensor::new(ids.as_slice(), &engine.device)?.unsqueeze(0)?;
    let attention_mask = Tensor::new(mask.as_slice(), &engine.device)?.unsqueeze(0)?;
    let token_types = Tensor::new(token_type_ids.as_slice(), &engine.device)?.unsqueeze(0)?;

    let embeddings = engine
        .model
        .forward(&input_ids, &token_types, Some(&attention_mask))?;

    // Mean pooling weighted by attention mask
    let mask_f32 = attention_mask.to_dtype(DTYPE)?.unsqueeze(2)?;
    let sum_embeddings = embeddings.broadcast_mul(&mask_f32)?.sum(1)?;
    let sum_mask = mask_f32.sum(1)?.clamp(1e-9, f64::MAX)?;
    let pooled = sum_embeddings.broadcast_div(&sum_mask)?.squeeze(0)?;

    // L2 normalization
    let norm = pooled.sqr()?.sum_all()?.sqrt()?;
    let normalized = pooled.broadcast_div(&norm)?;

    Ok(normalized.to_vec1::<f32>()?)
}

/// Ranks songs by cosine similarity against a query embedding vector.
pub fn semantic_search_songs(
    query_vector: Vec<f32>,
    library: Vec<SongVector>,
    top_k: usize,
) -> Vec<SemanticMatch> {
    if query_vector.is_empty() || library.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut scored: Vec<SemanticMatch> = library
        .par_iter()
        .filter_map(|song| {
            if song.vector.len() != query_vector.len() {
                return None;
            }
            let dot: f32 = query_vector
                .iter()
                .zip(song.vector.iter())
                .map(|(a, b)| a * b)
                .sum();
            Some(SemanticMatch {
                path: song.path.clone(),
                score: dot,
            })
        })
        .collect();

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(top_k);
    scored
}
