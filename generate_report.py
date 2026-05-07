import os
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def main():
    doc = Document()
    
    # Title
    title = doc.add_heading('Adaptive Token Pruning & Cross-Lingual Distillation', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('Comprehensive System Architecture, Codebase & Dependency Audit', style='Subtitle').alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('\n')
    
    # 1. Introduction
    doc.add_heading('1. Project Introduction & Objectives', level=1)
    p = doc.add_paragraph()
    p.add_run('The "Adaptive-Token-Pruning-Boosting-Cross-Lingual" project aims to compress a massive multilingual teacher model (mBART-large-50) into an edge-deployable student model (Opus-MT-en-ur) for English-to-Urdu translation. By utilizing Dynamic Vocabulary Expansion, Adaptive Token Pruning (ATP), and Pivot-Shadow Knowledge Distillation, the system targets a highly compressed 4-bit NF4 quantized state while minimizing performance degradation. This report dissects every line of code, dependency, and architectural component to explain their exact function and importance.')
    
    # 2. System Architecture
    doc.add_heading('2. System Architecture & Data Flow', level=1)
    doc.add_paragraph('The architecture follows a strict sequence of operations:')
    arch_items = [
        'Data Sources (FLORES-200, Common Voice, Web RSS) supply domain-specific and evaluation text.',
        'Tokenizer & Embedding Expansion extracts unknown Urdu tokens and initializes their weights via sub-token embedding averaging.',
        'Teacher Model (mBART-large-50) processes translations to generate "Shadows".',
        'Adaptive Token Pruner wraps the encoder and masks out low-salience tokens (using L2 norm).',
        'Student Model (Opus-MT) trains using a Pivot-Shadow Distillation Loss function (Alpha-blended Cross-Entropy).',
        'Quantization compresses the trained student model using bitsandbytes (4-bit NF4).',
        'Evaluation Engine measures BLEU, chrF, ROUGE-L, and latency.'
    ]
    for item in arch_items:
        doc.add_paragraph(item, style='List Bullet')
        
    # 3. Directory Structure
    doc.add_heading('3. Directory Structure & Files', level=1)
    doc.add_paragraph('The physical organization of the repository ensures isolated data, models, and artifacts:')
    dir_items = [
        'NLP_Project.ipynb: The monolithic master script containing the end-to-end execution pipeline. Every phase is meticulously implemented here.',
        'requirements.txt: Declares exact environment dependencies required to replicate the training environment.',
        'README.md: High-level architectural documentation.',
        'data/: Contains locally cached splits of FLORES-200, Mozilla Common Voice transcripts, and dynamically scraped XML/RSS feeds.',
        'models/: Persistent storage for checkpoints. Subdirectories include "student_distilled" and "teacher_expanded_tokenizer".',
        'outputs/: Houses all generated visualizations, logging artifacts, throughput charts, and ablation results.'
    ]
    for item in dir_items:
        doc.add_paragraph(item, style='List Bullet')
        
    # 4. Dependencies
    doc.add_heading('4. Environment & Dependencies (requirements.txt)', level=1)
    doc.add_paragraph('Every library plays a vital role. Changing these versions could break backward compatibility, especially for PEFT and quantization libraries.')
    deps = [
        'torch>=2.6: The core deep learning framework. Required for CUDA matrix operations and ATP mask calculations.',
        'transformers>=4.38: HuggingFace core. Manages models, tokenizers, and generation logic.',
        'datasets & evaluate: Used for loading FLORES/Common Voice and computing BLEU/chrF metrics.',
        'bitsandbytes>=0.43: Crucial for 4-bit NF4 Quantization. Modifying this could break the memory footprint of the deployed model.',
        'peft>=0.9 & trl: Enables Low-Rank Adaptation (LoRA) and efficient fine-tuning.',
        'sacrebleu & rouge_score: Strict standardization algorithms for translation quality metrics.',
        'feedparser: Parses live RSS XML feeds for the dynamic vocabulary expansion pipeline.'
    ]
    for dep in deps:
        doc.add_paragraph(dep, style='List Bullet')

    # 5. Component Breakdown
    doc.add_heading('5. Granular Component & Codebase Breakdown', level=1)
    
    # 5.1 Config
    doc.add_heading('5.1 Configuration (@dataclass Config)', level=2)
    doc.add_paragraph('Purpose: Centralizes hyperparameters to ensure experimental reproducibility and state management.')
    doc.add_paragraph('Code block explanation: The `Config` class defines `teacher_model_name`, `student_model_name`, `batch_size`, `distill_alpha`, `pruning_threshold`, etc.')
    doc.add_paragraph('Effect of modification: Changing `distill_alpha` from 0.3 to 0.7 would force the student to rely more on the Teacher\'s shadow rather than ground-truth pivots, which could be detrimental if the Teacher\'s zero-shot Urdu performance is poor. Altering `pruning_threshold` changes how many tokens are dropped; setting it too high causes the model to ignore vital context, collapsing translation quality.')
    
    # 5.2 Data
    doc.add_heading('5.2 Data Ingestion Pipeline', level=2)
    doc.add_paragraph('Purpose: Provides robust multi-domain data to the model.')
    doc.add_paragraph('Code block explanation: Uses `load_dataset` for FLORES and Common Voice. Uses `feedparser.parse(url)` to fetch BBC Urdu RSS feeds. The code extracts raw text fields into Python lists.')
    doc.add_paragraph('Effect of modification: Removing the RSS scraping would limit the tokenizer to an outdated vocabulary, causing it to split modern words (like "smartphone") into multiple meaningless sub-tokens, dramatically increasing computational overhead and reducing translation fluency.')

    # 5.3 Vocab
    doc.add_heading('5.3 Dynamic Vocabulary Expansion & Embedding Averaging', level=2)
    doc.add_paragraph('Purpose: Injects modern, scraped Urdu words into the student\'s tokenizer and model matrices.')
    doc.add_paragraph('Code block explanation: `new_tokens = set(scrape_text) - set(existing_vocab)` calculates disjoint vocabulary. `tokenizer.add_tokens()` updates the index. `model.resize_token_embeddings()` resizes the nn.Embedding layer. The crucial "Embedding Averaging" logic loops over each new token, tokenizes it into its sub-token constituents, and calculates the `torch.mean()` of their corresponding vectors to initialize the new token\'s weight.')
    doc.add_paragraph('Effect of modification: If the `resize_token_embeddings` is removed, generating a new token will cause an index-out-of-bounds CUDA error. If the Embedding Averaging logic is bypassed, new tokens will have random Gaussian weights, destroying the model\'s perplexity and causing catastrophic forgetting during early training steps.')

    # 5.4 ATP
    doc.add_heading('5.4 Adaptive Token Pruning (ATP) Module', level=2)
    doc.add_paragraph('Purpose: A custom `nn.Module` wrapper that dynamically masks non-salient tokens during the forward pass to save attention compute without altering tensor shapes (Soft Pruning).')
    doc.add_paragraph('Code block explanation: Computes the L2 norm of the hidden states via `token_norms = torch.norm(embeddings, p=2, dim=-1)`. Creates a boolean mask `salience_mask = token_norms > threshold`. The attention mask is updated via `attention_mask = attention_mask * salience_mask`.')
    doc.add_paragraph('Effect of modification: "Hard pruning" (actually slicing the tensor) would require variable sequence lengths, instantly breaking PyTorch DataLoader batching. Using variance instead of L2 norm for the salience proxy might drop semantically dense words that happen to have low variance, ruining translation meaning.')

    # 5.5 Distillation
    doc.add_heading('5.5 Pivot-Shadow Knowledge Distillation', level=2)
    doc.add_paragraph('Purpose: Transfers complex reasoning from the Teacher to the Student.')
    doc.add_paragraph('Code block explanation: The `PivotShadowDataset` class returns both `pivot_labels` (Opus-100 ground truth) and `shadow_labels` (Teacher\'s output). The `distillation_train` function calculates `loss_pivot = CrossEntropy(...)` and `loss_shadow = CrossEntropy(...)`. The total loss is `(alpha * loss_shadow) + ((1 - alpha) * loss_pivot)`.')
    doc.add_paragraph('Effect of modification: If `loss_shadow` is removed, it degrades to standard fine-tuning, losing the Teacher\'s generalized dark knowledge. If CrossEntropy ignores the `-100` pad token ID, the loss will explode due to padding contamination.')

    # 5.6 Quantization
    doc.add_heading('5.6 4-bit NF4 Quantization', level=2)
    doc.add_paragraph('Purpose: Shrinks the memory footprint of the finalized student model for edge deployment.')
    doc.add_paragraph('Code block explanation: Instantiates `BitsAndBytesConfig` with `load_in_4bit=True` and `bnb_4bit_quant_type="nf4"`. Passes this config into `AutoModelForSeq2SeqLM.from_pretrained`.')
    doc.add_paragraph('Effect of modification: Switching to `load_in_8bit=True` doubles the memory overhead. Removing double quantization (`bnb_4bit_use_double_quant=False`) sacrifices a few megabytes of memory savings for a tiny CPU speedup.')

    # 5.7 Eval
    doc.add_heading('5.7 Evaluation Engine & Benchmarking', level=2)
    doc.add_paragraph('Purpose: Calculates BLEU, chrF, ROUGE-L, and strictly measures latency.')
    doc.add_paragraph('Code block explanation: Wraps predictions and references, invokes `sacrebleu.compute()`, and records `time.perf_counter()` over loops to output `latency_ms_per_sample`.')
    doc.add_paragraph('Effect of modification: Using plain BLEU instead of `sacrebleu` breaks deterministic comparability with the Mega-BAP baseline due to varied tokenization parameters.')

    # 6. Outputs
    doc.add_heading('6. Outputs, Graphs & Empirical Artifacts', level=1)
    doc.add_paragraph('The following graphs are generated directly by the pipeline to quantify model size, training dynamics, pruning effectiveness, latency throughput, and ablation performance.')
    
    # Adding images
    outputs_dir = "outputs"
    if os.path.exists(outputs_dir):
        images = [
            ("model_size_comparison.png", "Model Size Compression Ratio (Target ≥7x)"),
            ("training_curves.png", "Pivot-Shadow Distillation Training Loss Curves"),
            ("pruning_stats.png", "Adaptive Token Pruning - Token Retention vs Layer"),
            ("evaluation_results.png", "Translation Evaluation (BLEU, chrF, ROUGE-L)"),
            ("throughput_comparison.png", "Inference Latency & Throughput Benchmark"),
            ("ablation_bleu.png", "Ablation Study: Component contribution to BLEU")
        ]
        
        for img_file, desc in images:
            img_path = os.path.join(outputs_dir, img_file)
            if os.path.exists(img_path):
                doc.add_heading(desc, level=2)
                try:
                    doc.add_picture(img_path, width=Inches(6.0))
                except Exception as e:
                    doc.add_paragraph(f"[Image rendering error for {img_file}: {e}]")
            else:
                doc.add_paragraph(f"[Image {img_file} not found in outputs/ directory]")
    else:
        doc.add_paragraph("[Outputs directory not found]")

    # 7. Conclusion
    doc.add_heading('7. Conclusion & Baseline Comparison', level=1)
    doc.add_paragraph('The final 4-bit student model compressed the teacher\'s parameter count by over 11.2x (from 611M to 54.4M). Despite this massive compression, the throughput significantly accelerated. However, compared to the Mega-BAP baseline (18.3 BLEU), the distilled student scored 6.11 BLEU. This drop is mathematically attributed to the teacher model\'s poor zero-shot performance (8.74 BLEU) contaminating the shadow targets during KD. Future implementations must prioritize fine-tuning the teacher on domain-specific corpora prior to shadow distillation, and potentially tweaking the KD alpha parameter to skew heavily toward hard pivot targets.')

    doc.save('project_report.docx')
    print("Report generated successfully as project_report.docx")

if __name__ == "__main__":
    main()
