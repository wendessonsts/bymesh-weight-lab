//! Routing traces: synthetic Zipf(s) generation (same law as the Python
//! lab, for apples-to-apples benchmarks) and JSONL loading of real traces
//! (one line per token: [[layer, expert], ...]).

use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;

use crate::gguf::ExpertKey;

/// Deterministic 64-bit RNG (splitmix64) — no external deps.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15))
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub struct ZipfTrace {
    layers: u32,
    top_k: usize,
    /// cumulative mass per layer-specific permutation
    cumulative: Vec<f64>,
    orders: Vec<Vec<u32>>,
    rng: Rng,
}

impl ZipfTrace {
    pub fn new(layers: u32, n_expert: u32, top_k: usize, s: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let weights: Vec<f64> = (1..=n_expert).map(|i| 1.0 / (i as f64).powf(s)).collect();
        let total: f64 = weights.iter().sum();
        let mut cumulative = Vec::with_capacity(n_expert as usize);
        let mut acc = 0.0;
        for w in &weights {
            acc += w / total;
            cumulative.push(acc);
        }
        // Layer-specific random ranking so skew is not aligned across layers.
        let orders = (0..layers)
            .map(|_| {
                let mut order: Vec<u32> = (0..n_expert).collect();
                for i in (1..order.len()).rev() {
                    let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                    order.swap(i, j);
                }
                order
            })
            .collect();
        Self {
            layers,
            top_k,
            cumulative,
            orders,
            rng,
        }
    }

    /// Experts activated by one token, grouped per layer in layer order.
    pub fn next_token(&mut self) -> Vec<Vec<ExpertKey>> {
        (0..self.layers)
            .map(|layer| {
                let mut picked: Vec<u32> = Vec::with_capacity(self.top_k);
                while picked.len() < self.top_k {
                    let u = self.rng.next_f64();
                    let rank = self.cumulative.partition_point(|&c| c < u);
                    let rank = rank.min(self.cumulative.len() - 1);
                    let expert = self.orders[layer as usize][rank];
                    if !picked.contains(&expert) {
                        picked.push(expert);
                    }
                }
                picked
                    .into_iter()
                    .map(|expert| ExpertKey { layer, expert })
                    .collect()
            })
            .collect()
    }
}

/// Load a real trace: JSONL, one array of [layer, expert] pairs per line.
pub fn load_jsonl(path: &Path) -> io::Result<Vec<Vec<Vec<ExpertKey>>>> {
    let file = std::fs::File::open(path)?;
    let mut tokens = Vec::new();
    for line in io::BufReader::new(file).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut by_layer: std::collections::BTreeMap<u32, Vec<ExpertKey>> =
            std::collections::BTreeMap::new();
        for pair in parse_pairs(line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? {
            by_layer.entry(pair.layer).or_default().push(pair);
        }
        tokens.push(by_layer.into_values().collect());
    }
    Ok(tokens)
}

/// Streaming JSONL writer used by the real decoder.  A token is committed as
/// one line only after every layer route has been recorded, so a truncated
/// run never leaves a syntactically partial JSON value behind.
pub struct TraceWriter {
    writer: BufWriter<std::fs::File>,
}

impl TraceWriter {
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self {
            writer: BufWriter::new(std::fs::File::create(path)?),
        })
    }

    pub fn write_token(&mut self, layers: &[Vec<ExpertKey>]) -> io::Result<()> {
        self.writer.write_all(b"[")?;
        let mut first = true;
        for keys in layers {
            for key in keys {
                if !first {
                    self.writer.write_all(b",")?;
                }
                first = false;
                write!(self.writer, "[{},{}]", key.layer, key.expert)?;
            }
        }
        self.writer.write_all(b"]\n")
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

#[derive(Debug, Clone)]
pub struct LayerTraceStats {
    pub layer: u32,
    pub accesses: u64,
    pub distinct_experts: usize,
    pub zipf_s: f64,
    pub static_hit: f64,
    pub che_hit: f64,
}

#[derive(Debug, Clone)]
pub struct TraceStats {
    pub tokens: usize,
    pub accesses: u64,
    pub layers: Vec<LayerTraceStats>,
}

/// Measure routing skew without assuming that every layer has the same rank
/// ordering. `cache_per_layer` may be fractional, matching the residency
/// planner; the static cache uses its integer floor.
pub fn trace_stats(
    tokens: &[Vec<Vec<ExpertKey>>],
    n_expert: u32,
    cache_per_layer: f64,
) -> io::Result<TraceStats> {
    if n_expert == 0 || !cache_per_layer.is_finite() || cache_per_layer < 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid expert count or cache size",
        ));
    }
    let mut counts: std::collections::BTreeMap<u32, Vec<u64>> = std::collections::BTreeMap::new();
    let mut accesses = 0u64;
    for token in tokens {
        for layer in token {
            for key in layer {
                if key.expert >= n_expert {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("expert {} is outside 0..{n_expert}", key.expert),
                    ));
                }
                let layer_counts = counts
                    .entry(key.layer)
                    .or_insert_with(|| vec![0; n_expert as usize]);
                layer_counts[key.expert as usize] += 1;
                accesses += 1;
            }
        }
    }
    let layers = counts
        .into_iter()
        .map(|(layer, counts)| {
            let layer_accesses: u64 = counts.iter().sum();
            let mut ranked = counts.clone();
            ranked.sort_unstable_by(|left, right| right.cmp(left));
            let probabilities: Vec<f64> = if layer_accesses == 0 {
                vec![0.0; ranked.len()]
            } else {
                ranked
                    .iter()
                    .map(|count| *count as f64 / layer_accesses as f64)
                    .collect()
            };
            let cached = (cache_per_layer.floor() as usize).min(probabilities.len());
            let static_hit = probabilities.iter().take(cached).sum();
            LayerTraceStats {
                layer,
                accesses: layer_accesses,
                distinct_experts: ranked.iter().filter(|count| **count > 0).count(),
                zipf_s: fit_zipf(&ranked),
                static_hit,
                che_hit: che_hit(&probabilities, cache_per_layer),
            }
        })
        .collect();
    Ok(TraceStats {
        tokens: tokens.len(),
        accesses,
        layers,
    })
}

fn fit_zipf(ranked_counts: &[u64]) -> f64 {
    let points: Vec<(f64, f64)> = ranked_counts
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
        .map(|(index, count)| (((index + 1) as f64).ln(), (*count as f64).ln()))
        .collect();
    if points.len() < 2 {
        return 0.0;
    }
    let x_mean = points.iter().map(|(x, _)| x).sum::<f64>() / points.len() as f64;
    let y_mean = points.iter().map(|(_, y)| y).sum::<f64>() / points.len() as f64;
    let numerator = points
        .iter()
        .map(|(x, y)| (x - x_mean) * (y - y_mean))
        .sum::<f64>();
    let denominator = points
        .iter()
        .map(|(x, _)| (x - x_mean).powi(2))
        .sum::<f64>();
    if denominator == 0.0 {
        0.0
    } else {
        (-numerator / denominator).max(0.0)
    }
}

fn che_hit(probabilities: &[f64], cache_items: f64) -> f64 {
    if cache_items <= 0.0 {
        return 0.0;
    }
    let observed = probabilities.iter().filter(|value| **value > 0.0).count();
    if cache_items >= observed as f64 {
        return probabilities.iter().sum::<f64>().min(1.0);
    }
    let mut low = 0.0f64;
    let mut high = 1.0f64;
    while probabilities
        .iter()
        .map(|p| 1.0 - (-p * high).exp())
        .sum::<f64>()
        < cache_items
    {
        high *= 2.0;
        if !high.is_finite() {
            return probabilities.iter().sum::<f64>().min(1.0);
        }
    }
    for _ in 0..100 {
        let middle = (low + high) * 0.5;
        let filled = probabilities
            .iter()
            .map(|p| 1.0 - (-p * middle).exp())
            .sum::<f64>();
        if filled < cache_items {
            low = middle;
        } else {
            high = middle;
        }
    }
    let characteristic_time = (low + high) * 0.5;
    probabilities
        .iter()
        .map(|p| p * (1.0 - (-p * characteristic_time).exp()))
        .sum()
}

/// Minimal parser for [[a,b],[c,d],...] — avoids a JSON dependency.
fn parse_pairs(line: &str) -> Result<Vec<ExpertKey>, String> {
    let inner = line
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or("line must be a JSON array")?;
    let mut pairs = Vec::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        let start = rest.find('[').ok_or("expected [")?;
        let end = rest[start..].find(']').ok_or("expected ]")? + start;
        let body = &rest[start + 1..end];
        let mut nums = body.split(',').map(|n| n.trim().parse::<u32>());
        let layer = nums
            .next()
            .ok_or("missing layer")?
            .map_err(|e| e.to_string())?;
        let expert = nums
            .next()
            .ok_or("missing expert")?
            .map_err(|e| e.to_string())?;
        pairs.push(ExpertKey { layer, expert });
        rest = rest[end + 1..].trim_start_matches(',').trim();
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_roundtrips_through_loader() {
        let directory = std::env::temp_dir().join(format!(
            "moe-trace-writer-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("routes.jsonl");
        let token = vec![
            vec![ExpertKey {
                layer: 0,
                expert: 3,
            }],
            vec![
                ExpertKey {
                    layer: 1,
                    expert: 7,
                },
                ExpertKey {
                    layer: 1,
                    expert: 8,
                },
            ],
        ];
        let mut writer = TraceWriter::create(&path).unwrap();
        writer.write_token(&token).unwrap();
        writer.flush().unwrap();
        drop(writer);
        assert_eq!(load_jsonl(&path).unwrap(), vec![token]);
        std::fs::remove_dir_all(directory).ok();
    }

    #[test]
    fn che_hit_is_one_when_cache_holds_every_observed_expert() {
        let probabilities = [0.5, 0.3, 0.2, 0.0, 0.0];
        assert_eq!(che_hit(&probabilities, 3.0), 1.0);
        assert!(che_hit(&probabilities, 2.0).is_finite());
    }

    #[test]
    fn empirical_stats_detect_skew_and_bound_hits() {
        let tokens = (0..100)
            .map(|token| {
                vec![vec![
                    ExpertKey {
                        layer: 0,
                        expert: 0,
                    },
                    ExpertKey {
                        layer: 0,
                        expert: if token % 10 == 0 { 2 } else { 1 },
                    },
                ]]
            })
            .collect::<Vec<_>>();
        let stats = trace_stats(&tokens, 4, 2.0).unwrap();
        assert_eq!(stats.tokens, 100);
        assert_eq!(stats.accesses, 200);
        assert_eq!(stats.layers[0].distinct_experts, 3);
        assert!(stats.layers[0].zipf_s > 0.0);
        assert!((0.0..=1.0).contains(&stats.layers[0].static_hit));
        assert!((0.0..=1.0).contains(&stats.layers[0].che_hit));
    }
}
