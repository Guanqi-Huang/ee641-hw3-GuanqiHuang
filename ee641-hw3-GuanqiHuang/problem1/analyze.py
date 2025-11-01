"""
Analysis and visualization of attention patterns.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask


def extract_attention_weights(model, dataloader, device, num_samples=100):
    """
    Extract attention weights from model for analysis.

    Args:
        model: Trained transformer model
        dataloader: Data loader
        device: Device to run on
        num_samples: Number of samples to analyze

    Returns:
        Dictionary containing attention weights and sample data
    """
    model.eval()

    all_encoder_attentions = []
    all_decoder_self_attentions = []
    all_decoder_cross_attentions = []
    all_inputs = []
    all_targets = []

    samples_collected = 0

    with torch.no_grad():
        for batch in dataloader:
            if samples_collected >= num_samples:
                break

            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            batch_size = inputs.size(0)

            # TODO: Modify model forward pass to return attention weights
            # This requires updating the model to store/return attention weights

            # For now, we'll need to hook into the attention layers
            encoder_attentions = []
            decoder_self_attentions = []
            decoder_cross_attentions = []

            # Register hooks to capture attention weights
            def make_hook(attention_list):
                def hook(module, input, output):
                    # output is (attention_output, attention_weights)
                    attention_list.append(output[1].detach().cpu())
                return hook

            # TODO: Register hooks on attention layers
            # You'll need to access model.encoder_layers[i].self_attn
            # and model.decoder_layers[i].self_attn, cross_attn
            encode_hook = []
            decode_hook = []
            for layer in getattr(model, "encoder", []):
              encode_hook.append(layer.self_att.register_forward_hook(make_hook(encoder_attentions)))
            for layer in getattr(model, "decoder", []):
              decode_hook.append(layer.self_att.register_forward_hook(make_hook(decoder_self_attentions)))
              decode_hook.append(layer.cross_att.register_forward_hook(make_hook(decoder_cross_attentions)))
            # Forward pass
            # TODO: Run model forward pass
            bwgin_seq = torch.full((batch_size, 1), 0, dtype=targets.dtype, device=targets.device)
            decode_input = torch.cat([bwgin_seq, targets[:, :-1]], dim=1)  
            tgt_mask = create_causal_mask(decode_input.size(1), device=device)
            _ = model(inputs, decode_input, tgt_mask=tgt_mask)

            # Collect samples
            samples_to_take = min(batch_size, num_samples - samples_collected)
            all_inputs.extend(inputs[:samples_to_take].cpu().numpy())
            all_targets.extend(targets[:samples_to_take].cpu().numpy())

            # TODO: Collect attention weights from hooks
            all_encoder_attentions.extend(encoder_attentions)
            all_decoder_self_attentions.extend(decoder_self_attentions)
            all_decoder_cross_attentions.extend(decoder_cross_attentions)
            samples_collected += samples_to_take

            for i in (encode_hook+decode_hook):
              i.remove()
    return {
        'encoder_attention': all_encoder_attentions,
        'decoder_self_attention': all_decoder_self_attentions,
        'decoder_cross_attention': all_decoder_cross_attentions,
        'inputs': all_inputs,
        'targets': all_targets
    }


def visualize_attention_pattern(attention_weights, input_tokens, output_tokens,
                               title="Attention Pattern", save_path=None):
    """
    Visualize attention weights as heatmap.

    Args:
        attention_weights: Attention weights [num_heads, out_len, in_len]
        input_tokens: Input token labels
        output_tokens: Output token labels
        title: Plot title
        save_path: Path to save figure
    """
    num_heads = attention_weights.shape[0]

    # Create figure with subplots for each head
    fig, axes = plt.subplots(
        2, (num_heads + 1) // 2,
        figsize=(5 * ((num_heads + 1) // 2), 8)
    )
    axes = axes.flatten()

    for head_idx in range(num_heads):
        ax = axes[head_idx]

        # Plot heatmap
        sns.heatmap(
            attention_weights[head_idx],
            ax=ax,
            cmap='Blues',
            cbar=True,
            square=True,
            xticklabels=input_tokens,
            yticklabels=output_tokens,
            vmin=0,
            vmax=1
        )

        ax.set_title(f'Head {head_idx + 1}')
        ax.set_xlabel('Input Position')
        ax.set_ylabel('Output Position')

    # Hide unused subplots
    for idx in range(num_heads, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def analyze_head_specialization(attention_data, output_dir):
    """
    Analyze what each attention head specializes in.

    Args:
        attention_data: Dictionary with attention weights and samples
        output_dir: Directory to save analysis results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Analyze encoder self-attention
    print("Analyzing encoder self-attention patterns...")

    # TODO: For each head, compute statistics:
    # - Average attention to operator token
    # - Average attention to same position (diagonal)
    # - Average attention to carry positions
    # - Entropy of attention distribution

    head_stats = {}

    # TODO: Implement analysis
    encoder_list = attention_data.get("encoder_attention", [])
    if len(encoder_list)>0:
      encode = torch.cat(encoder_list, dim=0)
      encode = encode / (encode.sum(dim=-1, keepdim=True) + 1e-9)
      diag = torch.diagonal(encode,dim1=2,dim2=3)
      diag_mean = diag.mean(dim=(0, 2)).tolist()
      p = encode.clamp_min(1e-9)
      entropy = (-p * p.log()).sum(dim=-1).mean(dim=(0, 2)).tolist()
      head_stats["encoder"] = {"mean_diagonal": diag_mean, "entropy": entropy}

    # Save analysis results
    with open(output_dir / 'head_analysis.json', 'w') as f:
        json.dump(head_stats, f, indent=2)

    return head_stats


def ablation_study(model, dataloader, device, output_dir):
    """
    Perform head ablation study.

    Test model performance when individual heads are disabled.

    Args:
        model: Trained model
        dataloader: Test dataloader
        device: Device to run on
        output_dir: Directory to save results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running head ablation study...")

    # Get baseline accuracy
    baseline_acc = evaluate_model(model, dataloader, device)
    print(f"Baseline accuracy: {baseline_acc:.2%}")

    ablation_results = {'baseline': baseline_acc}

    # TODO: For each layer and head:
    # 1. Temporarily zero out the head's output
    # 2. Evaluate model performance
    # 3. Restore the head
    # 4. Record the performance drop
    for layer_idx, layer in enumerate(getattr(model, "decoder", [])):
        att = layer.self_att
        num_heads = (getattr(att, "num_heads", None))
        d_k = att.w_o.weight.shape[1] // num_heads
        for i in range(num_heads):
            start, end = i * d_k, (i+1) * d_k
            backup = att.w_o.weight[:, start:end].clone()
            with torch.no_grad():
                att.w_o.weight[:, start:end] = 0.0
            acc = evaluate_model(model, dataloader, device)
            ablation_results[f"decoder{layer_idx+1}_head{i+1}"] = acc
            with torch.no_grad():
              att.w_o.weight[:, start:end] = backup
    # Save ablation results
    with open(output_dir / 'ablation_results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)

    # Create visualization of head importance
    plot_head_importance(ablation_results, output_dir / 'head_importance.png')

    return ablation_results


def evaluate_model(model, dataloader, device):
    """
    Evaluate model accuracy.

    Args:
        model: Model to evaluate
        dataloader: Test dataloader
        device: Device to run on

    Returns:
        Accuracy
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            # TODO: Generate predictions
            # TODO: Compare with targets
            # TODO: Count correct sequences
            pred = model.generate(inputs, max_len=targets.size(1))
            mask = (targets != 0)
            match = (~mask) | (pred == targets)
            correct_seq = match.all(dim=1)
            correct += correct_seq.sum().item()
            total += targets.size(0)

    return correct / total


def plot_head_importance(ablation_results, save_path):
    """
    Visualize head importance from ablation study.

    Args:
        ablation_results: Dictionary of ablation results
        save_path: Path to save figure
    """
    # Extract performance drops for each head
    baseline = ablation_results['baseline']

    # TODO: Create bar plot showing accuracy drop when each head is removed
    head_label = []
    acc_drop = []
    for i in ablation_results:
      if i != 'baseline':
        head_label.append(i)
        drop = baseline-ablation_results[i]
        acc_drop.append(drop)
    plt.figure(figsize=(12, 6))

    # TODO: Plot bars for each head
    plt.bar(range(len(head_label)), acc_drop)
    plt.xlabel('Head')
    plt.ylabel('Accuracy Drop')
    plt.title('Head Importance (Accuracy Drop When Removed)')
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_example_predictions(model, dataloader, device, output_dir, num_examples=5):
    """
    Visualize model predictions on example inputs.

    Args:
        model: Trained model
        dataloader: Data loader
        device: Device to run on
        output_dir: Directory to save visualizations
        num_examples: Number of examples to visualize
    """
    output_dir = Path(output_dir)
    (output_dir / 'examples').mkdir(parents=True, exist_ok=True)

    model.eval()

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= num_examples:
                break

            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            # Take first sample from batch
            input_seq = inputs[0:1]
            target_seq = targets[0]

            # Generate prediction
            # TODO: Use model.generate() to get prediction
            prediction = model.generate(input_seq, max_len=target_seq.size(0))

            # Convert to strings for visualization
            input_str = ' '.join(map(str, input_seq[0].cpu().numpy()))
            target_str = ''.join(map(str, target_seq.cpu().numpy()))
            pred_str = ''.join(map(str, prediction[0].cpu().numpy()))

            print(f"\nExample {batch_idx + 1}:")
            print(f"  Input:  {input_str}")
            print(f"  Target: {target_str}")
            print(f"  Pred:   {pred_str}")
            print(f"  Correct: {target_str == pred_str}")

            # TODO: Extract and visualize attention for this example
            # Save attention heatmaps to output_dir / 'examples' / f'example_{batch_idx}.png'
            min_batch = {'input': input_seq, 'target': target_seq.unsqueeze(0)}
            att = extract_attention_weights(model, [min_batch], device, num_samples=1)
            if att['decoder_cross_attention']:
              weight = att['decoder_cross_attention'][0][0]
              visualize_attention_pattern(
                  weight,
                  input_tokens=list(range(weight.shape[-1])),
                  output_tokens=list(range(weight.shape[-2])),
                  title=f'Example {batch_idx + 1}',
                  save_path=(output_dir / 'examples' / f'example_{batch_idx}.png')
              )



def main():
    parser = argparse.ArgumentParser(description='Analyze attention patterns')
    parser.add_argument('--model-path', required=True, help='Path to trained model')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to analyze')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    # Load model
    vocab_size = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=512
    ).to(args.device)

    model.load_state_dict(torch.load(args.model_path))
    print(f"Loaded model from {args.model_path}")

    # Load data
    _, _, test_loader = create_dataloaders(args.data_dir, args.batch_size)

    # Create output directories
    output_dir = Path(args.output_dir)
    (output_dir / 'attention_patterns').mkdir(parents=True, exist_ok=True)
    (output_dir / 'head_analysis').mkdir(parents=True, exist_ok=True)

    # Extract attention weights
    print("Extracting attention weights...")
    attention_data = extract_attention_weights(
        model, test_loader, args.device, args.num_samples
    )
    def normalize_heads(w):
      w = torch.as_tensor(w)
      if w.ndim == 4:        # [B,H,T,S]
          w = w[0]
      elif w.ndim == 3:
          if w.shape[0] <= 16:   # probably [H,T,S]
              pass
          else:
              w = w[0].unsqueeze(0)  # [1,T,S]
      elif w.ndim == 2:
        w = w.unsqueeze(0)
      w = w.float()
      w = w / (w.sum(dim=-1, keepdim=True).clamp_min(1e-9))
      return w.numpy()
    for name, tensors in [
    ("encoder", attention_data.get("encoder_attention", [])),
    ("decoder_self", attention_data.get("decoder_self_attention", [])),
    ("decoder_cross", attention_data.get("decoder_cross_attention", [])),
    ]:
      if not tensors:
        print(f"No {name} attention captured.")
        continue
      w = normalize_heads(tensors[0])  # [H,T,S]
      input_tokens = list(range(w.shape[-1]))
      output_tokens = list(range(w.shape[-2]))

      for h in range(w.shape[0]):
        save_path = (output_dir / "attention_patterns" / f"{name}_head{h+1}.png")
        visualize_attention_pattern(
            w[h:h+1],
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            title=f"{name}_head_{h+1}",
            save_path=save_path
        )
    # Analyze head specialization
    head_stats = analyze_head_specialization(
        attention_data, output_dir / 'head_analysis'
    )

    # Run ablation study
    ablation_results = ablation_study(
        model, test_loader, args.device, output_dir / 'head_analysis'
    )

    # Visualize example predictions
    visualize_example_predictions(
        model, test_loader, args.device, output_dir, num_examples=5
    )

    print(f"\nAnalysis complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()