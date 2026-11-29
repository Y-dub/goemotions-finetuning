| System | Test macro-F1 | Micro-F1 | Macro-F1 @0.5 | Δ macro-F1 vs baseline (95% CI) | Negation persistence: templates / real | Trainable params | Train time |
|---|---|---|---|---|---|---|---|
| tfidf_logreg | 0.466 | 0.540 | 0.422 | – | 92% / 87% | – | 4.4 min |
| roberta_full | 0.476 | 0.604 | 0.454 | +0.010 (-0.012 to +0.034) | 13% / 24% | 124.7M | 7.4 min |
| distilbert_full | 0.509 | 0.598 | 0.452 | +0.044 (+0.020 to +0.066) | 25% / 28% | 67.0M | 4.0 min |
| distilbert_lora | 0.518 | 0.597 | 0.494 | +0.053 (+0.033 to +0.073) | 20% / 57% | 907k | 2.1 min |

Probes: 127 template pairs, 200 rewritten test comments. Persistence = share of probes where the emotion detected on the original sentence is still predicted after negation (lower is better).
