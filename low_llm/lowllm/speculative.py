"""
speculative.py — Speculative Decoding Engine for LowLLM
=========================================================
Implements Route B: Custom Speculative Decoding Loop for fast layer-streamed
inference on Apple Silicon and memory-constrained consumer hardware.

Core mechanics:
  1. A small, lightweight Draft Model resident in unified RAM rapidly proposes
     K candidate tokens (in ~tens of milliseconds).
  2. The Target Model (LowLLM streaming model) validates all K candidate tokens
     in a single batched sequence forward sweep across its layers on SSD.
  3. Matched tokens are accepted; the first mismatch is corrected using the target
     model's top prediction.
  4. Disk I/O frequency is slashed by 3x–5x compared to serial layer-by-layer offloading.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Union
import time
import gc

import torch
import psutil


@dataclass
class SpeculativeMetrics:
    """Telemetry and performance metrics for a speculative decoding session."""
    prompt: str
    generated_text: str
    total_tokens_generated: int
    total_drafted_tokens: int
    total_accepted_tokens: int
    acceptance_rate: float
    total_sweeps: int
    draft_time_sec: float
    verify_time_sec: float
    total_time_sec: float
    tokens_per_second: float
    effective_speedup: float
    peak_ram_gb: float

    def summary(self) -> str:
        w = 68
        lines = [
            "═" * w,
            "         🚀  LowLLM Speculative Decoding Benchmark Report",
            "═" * w,
            f"  Tokens Generated      : {self.total_tokens_generated} tokens",
            f"  Target Disk Sweeps    : {self.total_sweeps} sweeps",
            f"  Tokens per Sweep      : {self.total_tokens_generated / max(1, self.total_sweeps):.2f} tokens/sweep",
            f"  Draft Tokens Proposed : {self.total_drafted_tokens} tokens",
            f"  Candidate Acceptance  : {self.total_accepted_tokens}/{self.total_drafted_tokens} ({self.acceptance_rate * 100:.1f}%)",
            "─" * w,
            f"  Draft Phase Time      : {self.draft_time_sec:.2f}s ({(self.draft_time_sec / max(0.001, self.total_time_sec)) * 100:.1f}%)",
            f"  Target Verify Time    : {self.verify_time_sec:.2f}s ({(self.verify_time_sec / max(0.001, self.total_time_sec)) * 100:.1f}%)",
            f"  Total Wall-Clock Time : {self.total_time_sec:.2f}s",
            f"  Generation Speed      : {self.tokens_per_second:.2f} tok/s",
            f"  Effective Speedup     : {self.effective_speedup:.2f}x (vs serial 1-tok sweeps)",
            f"  Peak System RAM Used  : {self.peak_ram_gb:.2f} GB",
            "═" * w,
        ]
        return "\n".join(lines)


def _bar(value: float, max_value: float, width: int = 20, fill: str = "█", empty: str = "░") -> str:
    filled = int(round(value / max_value * width)) if max_value > 0 else 0
    return fill * min(filled, width) + empty * (width - min(filled, width))


class SpeculativeEngine:
    """
    Speculative Decoding Engine that coordinates a fast RAM-resident draft model
    with a layer-streamed target model (LowLLM / AirLLM).
    """

    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        device: str = "mps",
        lookahead_k: int = 4,
        temperature: float = 0.0,
        verbose: bool = True,
    ):
        """
        Parameters
        ----------
        target_model : LowLLMBaseModel or HuggingFace model
            The high-capacity target model that streams layers from disk.
        draft_model : nn.Module
            The lightweight draft model kept resident in RAM/MPS.
        tokenizer : AutoTokenizer
            Shared tokenizer for encoding and decoding tokens.
        device : str
            Compute device (default 'mps' for Apple Silicon).
        lookahead_k : int
            Speculative lookahead window size (number of draft tokens per sweep).
        temperature : float
            Sampling temperature (0.0 for deterministic greedy decoding).
        verbose : bool
            Whether to stream telemetry to stdout during generation.
        """
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.lookahead_k = max(1, lookahead_k)
        self.temperature = temperature
        self.verbose = verbose

        # Ensure draft model is in evaluation mode
        if hasattr(self.draft_model, "eval"):
            self.draft_model.eval()

        # Resolve stop token IDs
        self.stop_token_ids = set()
        if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
            if isinstance(tokenizer.eos_token_id, list):
                self.stop_token_ids.update(tokenizer.eos_token_id)
            else:
                self.stop_token_ids.add(tokenizer.eos_token_id)
        if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
            self.stop_token_ids.add(tokenizer.pad_token_id)

    def _flush_memory(self):
        gc.collect()
        if self.device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        elif self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(
        self,
        prompt: Union[str, torch.Tensor],
        max_new_tokens: int = 30,
        lookahead_k: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> SpeculativeMetrics:
        """
        Execute speculative draft-and-verify autoregressive decoding.

        Parameters
        ----------
        prompt : str or torch.Tensor
            Prompt text or input token IDs.
        max_new_tokens : int
            Maximum number of tokens to generate.
        lookahead_k : int, optional
            Override the default lookahead window for this call.
        progress_callback : callable, optional
            Callback with signature (sweep_idx, total_tokens_now, latest_text).
        """
        k_val = lookahead_k if lookahead_k is not None else self.lookahead_k

        # ── 1. Prepare Input IDs ──────────────────────────────────────────────
        if isinstance(prompt, str):
            prompt_text = prompt
            input_ids = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=False,
            )["input_ids"].to(self.device)
        else:
            input_ids = prompt.to(self.device)
            prompt_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)

        prompt_len = input_ids.shape[1]
        generated = input_ids.clone()

        # Telemetry tracking
        total_drafted = 0
        total_accepted = 0
        sweeps = 0
        time_draft_total = 0.0
        time_verify_total = 0.0
        peak_ram = (psutil.virtual_memory().total - psutil.virtual_memory().available) / 1024**3

        t_start = time.perf_counter()

        if self.verbose:
            print(f"\n⚡ Starting LowLLM Speculative Decoding (K={k_val}, target device={self.device})")
            print(f"  Prompt tokens: {prompt_len} | Max new tokens: {max_new_tokens}\n")
            print(f"  {'Sweep':<7} {'Draft Time':>11} {'Target Time':>12} {'Accepted':>10} {'Rate':>7} {'Visual':>14}")
            print(f"  {'─'*7} {'─'*11} {'─'*12} {'─'*10} {'─'*7} {'─'*14}")

        # ── 2. Speculative Decode Loop ────────────────────────────────────────
        while generated.shape[1] - prompt_len < max_new_tokens:
            sweeps += 1
            curr_len = generated.shape[1]
            remaining = max_new_tokens - (curr_len - prompt_len)
            curr_k = min(k_val, max(1, remaining))

            # ── Phase A: Draft Model Rapid Generation (In RAM) ────────────────
            t_d0 = time.perf_counter()
            draft_seq = generated.clone()

            for _ in range(curr_k):
                with torch.no_grad():
                    d_out = self.draft_model(draft_seq)
                    d_logits = d_out.logits[:, -1, :]
                    if self.temperature > 0.0:
                        probs = torch.softmax(d_logits / self.temperature, dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1)
                    else:
                        next_tok = torch.argmax(d_logits, dim=-1, keepdim=True)

                draft_seq = torch.cat([draft_seq, next_tok], dim=-1)
                # If draft hit an EOS token, stop drafting further in this step
                if next_tok.item() in self.stop_token_ids:
                    break

            t_draft_step = time.perf_counter() - t_d0
            time_draft_total += t_draft_step

            candidate_tokens = draft_seq[:, curr_len:]
            actual_k = candidate_tokens.shape[1]
            total_drafted += actual_k

            # ── Phase B: Target Model Batched Verification (SSD Streaming) ────
            t_v0 = time.perf_counter()
            with torch.no_grad():
                target_out = self.target_model(draft_seq)
                target_logits = target_out.logits

            t_verify_step = time.perf_counter() - t_v0
            time_verify_total += t_verify_step

            # Evaluate predictions: position curr_len-1 predicts candidate 0, etc.
            # Slice indices from curr_len - 1 up to draft_seq.shape[1]
            eval_slice = target_logits[:, (curr_len - 1) : draft_seq.shape[1], :]
            if self.temperature > 0.0:
                target_preds = torch.argmax(eval_slice, dim=-1)
            else:
                target_preds = torch.argmax(eval_slice, dim=-1)

            # ── Phase C: Compare Candidate vs Target Predictions ──────────────
            n_accepted = 0
            for i in range(actual_k):
                cand_id = candidate_tokens[0, i].item()
                tgt_id = target_preds[0, i].item()
                if cand_id == tgt_id:
                    n_accepted += 1
                else:
                    break  # first mismatch

            total_accepted += n_accepted

            # Construct accepted batch:
            # Matched candidate tokens + 1 authoritative correction token from target
            accepted_tokens = candidate_tokens[:, :n_accepted]
            correction_token = target_preds[:, n_accepted : n_accepted + 1]
            newly_added = torch.cat([accepted_tokens, correction_token], dim=-1)

            generated = torch.cat([generated, newly_added], dim=-1)

            # Track peak memory
            ram_now = (psutil.virtual_memory().total - psutil.virtual_memory().available) / 1024**3
            peak_ram = max(peak_ram, ram_now)

            # Telemetry row
            rate_pct = (n_accepted / actual_k) * 100 if actual_k > 0 else 0.0
            if self.verbose:
                print(
                    f"  #{sweeps:<5} "
                    f"{t_draft_step:>10.3f}s "
                    f"{t_verify_step:>11.2f}s "
                    f"{n_accepted}/{actual_k:>2}      "
                    f"{rate_pct:>5.0f}% "
                    f"{_bar(n_accepted, curr_k, width=12)}"
                )

            if progress_callback:
                partial_text = self.tokenizer.decode(
                    generated[0, prompt_len:], skip_special_tokens=True
                )
                progress_callback(sweeps, generated.shape[1] - prompt_len, partial_text)

            # Check if any newly added token is EOS
            hit_eos = False
            for tok_id in newly_added[0].tolist():
                if tok_id in self.stop_token_ids:
                    hit_eos = True
                    break
            if hit_eos:
                break

            self._flush_memory()

        # ── 3. Final Aggregation ──────────────────────────────────────────────
        t_total = time.perf_counter() - t_start
        total_gen_tokens = generated.shape[1] - prompt_len
        full_text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        gen_text = self.tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)

        acc_rate = (total_accepted / max(1, total_drafted))
        tok_s = total_gen_tokens / max(0.001, t_total)
        speedup = total_gen_tokens / max(1, sweeps)

        metrics = SpeculativeMetrics(
            prompt=prompt_text,
            generated_text=gen_text,
            total_tokens_generated=total_gen_tokens,
            total_drafted_tokens=total_drafted,
            total_accepted_tokens=total_accepted,
            acceptance_rate=acc_rate,
            total_sweeps=sweeps,
            draft_time_sec=time_draft_total,
            verify_time_sec=time_verify_total,
            total_time_sec=t_total,
            tokens_per_second=tok_s,
            effective_speedup=speedup,
            peak_ram_gb=peak_ram,
        )

        if self.verbose:
            print("\n" + metrics.summary())

        return metrics
