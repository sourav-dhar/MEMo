---
title: Google DeepMind's Gemma 4 Open Models
topics: [google, gemma, open-weights, ai-models]
date: 2026-09-29
source: https://huggingface.co/google/gemma-4-E4B-it
---
Google DeepMind's Gemma 4 family of open models is documented on a Hugging Face model card dated 29 September 2026. The card says Gemma 4 models are multimodal, handling text and image input, with audio supported on the E2B, E4B and 12B models, and generating text output. The release includes open-weights models in pre-trained and instruction-tuned variants under an Apache 2.0 license, with a context window of up to 256K tokens and support for over 140 languages.

The family comes in five sizes: E2B, E4B, 12B, 26B A4B and 31B, spanning both dense and mixture-of-experts architectures. According to the card, the small models have a 128K context window while the medium models support 256K. The "E" in E2B and E4B stands for effective parameters: E2B has 2.3B effective parameters (5.1B with embeddings) and E4B has 4.5B effective (8B with embeddings). The smaller models use Per-Layer Embeddings, which give each decoder layer its own small embedding for every token. The 12B model is described as unified, meaning an encoder-free architecture, with 11.95B parameters; the 31B dense model has 30.7B parameters and does not support audio.

Google DeepMind lists several advances: configurable thinking modes for reasoning, extended multimodality including video, optimization for on-device use on laptops and phones, native function calling for agents, improved coding benchmarks and native support for the system role. Architecturally, the models use a hybrid attention mechanism interleaving local sliding-window attention with full global attention, ending in a global layer, and global layers use unified keys and values with Proportional RoPE for memory efficiency.

The card positions the family for deployment from high-end phones to laptops and servers. It is an open-weights release, in contrast to the closed, API-delivered frontier models such as Gemini 4 Neon.
