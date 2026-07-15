//! Acceptance tests mirroring the Python lab's guarantees:
//! exact expert tiling, bit-exact reads, hard cache budget, trace parsing.

use std::io::Write;
use std::path::PathBuf;

use bymesh_moe_runtime::cache::ExpertCache;
use bymesh_moe_runtime::gguf::{expert_map, ExpertKey};
use bymesh_moe_runtime::io::IoPool;
use bymesh_moe_runtime::trace::{load_jsonl, Rng, ZipfTrace};

/// Build a minimal MoE GGUF: one dense f32 tensor + per-layer Q6_K
/// ffn_up_exps tensors (2 layers x 4 experts, 256x256 per expert).
fn build_tiny_gguf(dir: &std::path::Path) -> (PathBuf, Vec<(ExpertKey, Vec<u8>)>) {
    let layers = 2u32;
    let n_expert = 4u64;
    let rows = 256u64;
    let cols = 256u64;
    let blocks_per_expert = rows * cols / 256;
    let per_expert = blocks_per_expert * 210;

    let mut rng = Rng::new(5);
    let mut tensor_descs: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut expected = Vec::new();
    let mut offset = 0u64;

    let dense: Vec<u8> = (0..256).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
    tensor_descs.push(("token_embd.weight".into(), vec![64], 0, offset));
    offset += dense.len() as u64;
    payloads.push(dense);

    for layer in 0..layers {
        let payload: Vec<u8> = (0..per_expert * n_expert)
            .map(|_| (rng.next_u64() & 0xFF) as u8)
            .collect();
        for e in 0..n_expert {
            expected.push((
                ExpertKey {
                    layer,
                    expert: e as u32,
                },
                payload[(e * per_expert) as usize..((e + 1) * per_expert) as usize].to_vec(),
            ));
        }
        tensor_descs.push((
            format!("blk.{layer}.ffn_up_exps.weight"),
            vec![cols, rows, n_expert],
            14,
            offset,
        ));
        offset += payload.len() as u64;
        payloads.push(payload);
    }

    let path = dir.join("tiny.gguf");
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(b"GGUF").unwrap();
    file.write_all(&3u32.to_le_bytes()).unwrap();
    file.write_all(&(tensor_descs.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&0u64.to_le_bytes()).unwrap();
    for (name, dims, type_code, toffset) in &tensor_descs {
        file.write_all(&(name.len() as u64).to_le_bytes()).unwrap();
        file.write_all(name.as_bytes()).unwrap();
        file.write_all(&(dims.len() as u32).to_le_bytes()).unwrap();
        for d in dims {
            file.write_all(&d.to_le_bytes()).unwrap();
        }
        file.write_all(&type_code.to_le_bytes()).unwrap();
        file.write_all(&toffset.to_le_bytes()).unwrap();
    }
    let position = file.metadata().unwrap().len();
    let padding = (32 - position % 32) % 32;
    file.write_all(&vec![0u8; padding as usize]).unwrap();
    for payload in &payloads {
        file.write_all(payload).unwrap();
    }
    (path, expected)
}

#[test]
fn expert_map_tiles_exactly_and_reads_are_bit_exact() {
    let dir = std::env::temp_dir().join(format!("moe-rt-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (path, expected) = build_tiny_gguf(&dir);

    let map = expert_map(&path).unwrap();
    assert_eq!(map.n_layers, 2);
    assert_eq!(map.n_expert, 4);
    assert_eq!(map.slices.len(), 8);

    // Spans tile the expert region: contiguous, no overlap.
    let mut spans: Vec<_> = map
        .slices
        .values()
        .flatten()
        .map(|s| (s.offset, s.len))
        .collect();
    spans.sort();
    for pair in spans.windows(2) {
        assert_eq!(pair[0].0 + pair[0].1, pair[1].0, "gap or overlap in tiling");
    }
    let total: u64 = spans.iter().map(|(_, l)| l).sum();
    assert_eq!(total, map.expert_bytes);

    // Bit-exact reads through the cache.
    let pool = IoPool::open(&path, 4, false).unwrap();
    let mut cache = ExpertCache::new(&map, &pool, u64::MAX, 0.0, 0);
    for (key, payload) in &expected {
        cache.fetch_layer(&[*key]).unwrap();
        let buffers = cache.get(key).unwrap();
        let joined: Vec<u8> = buffers.concat();
        assert_eq!(
            &joined, payload,
            "layer {} expert {}",
            key.layer, key.expert
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cache_budget_is_a_hard_ceiling() {
    let dir = std::env::temp_dir().join(format!("moe-rt-budget-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (path, _) = build_tiny_gguf(&dir);
    let map = expert_map(&path).unwrap();
    let pool = IoPool::open(&path, 2, false).unwrap();
    let budget = 2 * map.slice_bytes;
    let mut cache = ExpertCache::new(&map, &pool, budget, 0.0, 0);
    for key in map.slices.keys() {
        cache.fetch_layer(&[*key]).unwrap();
        assert!(cache.resident_bytes() <= budget, "budget exceeded");
    }
    // Newest key is still resident (hit), an old one was evicted (miss).
    let last = *map.slices.keys().last().unwrap();
    let hits_before = cache.stats.hits;
    cache.fetch_layer(&[last]).unwrap();
    assert_eq!(cache.stats.hits, hits_before + 1);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn zipf_trace_shape_and_uniqueness() {
    let mut trace = ZipfTrace::new(4, 16, 8, 1.0, 3);
    let token = trace.next_token();
    assert_eq!(token.len(), 4);
    for (layer, keys) in token.iter().enumerate() {
        assert_eq!(keys.len(), 8);
        let mut experts: Vec<u32> = keys.iter().map(|k| k.expert).collect();
        assert!(keys.iter().all(|k| k.layer == layer as u32));
        experts.sort();
        experts.dedup();
        assert_eq!(experts.len(), 8, "duplicated expert in one layer");
    }
}

#[test]
fn jsonl_trace_parsing_roundtrip() {
    let dir = std::env::temp_dir().join(format!("moe-rt-jsonl-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.jsonl");
    std::fs::write(&path, "[[0, 3], [0, 5], [1, 2]]\n[[0, 1]]\n").unwrap();
    let tokens = load_jsonl(&path).unwrap();
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens[0].len(), 2); // two layers
    assert_eq!(tokens[0][0].len(), 2);
    assert_eq!(
        tokens[0][1][0],
        ExpertKey {
            layer: 1,
            expert: 2
        }
    );
    assert_eq!(
        tokens[1][0][0],
        ExpertKey {
            layer: 0,
            expert: 1
        }
    );
    std::fs::remove_dir_all(&dir).ok();
}
